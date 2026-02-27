use crate::{Dataset, config::LoadDataseConfig};
use brush_serde::{DeserializeError, SplatMessage, load_splat_from_ply};

use brush_vfs::BrushVfs;
use image::ImageError;
use std::{collections::HashMap, path::{Path, PathBuf}, sync::Arc};

pub mod colmap;
pub mod nerfstudio;

use thiserror::Error;

pub struct DatasetLoadResult {
    pub init_splat: Option<SplatMessage>,
    pub dataset: Dataset,
    pub warnings: Vec<String>,
}

#[derive(Error, Debug)]
pub enum FormatError {
    #[error("IO error while loading dataset.")]
    Io(#[from] std::io::Error),

    #[error("Error decoding JSON file.")]
    Json(#[from] serde_json::Error),

    #[error("Error decoding camera parameters: {0}")]
    InvalidCamera(String),

    #[error("Error when decoding format: {0}")]
    InvalidFormat(String),

    #[error("Error loading splat data: {0}")]
    PlyError(#[from] DeserializeError),

    #[error("Error loading image in data: {0}")]
    ImageError(#[from] ImageError),
}

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error("Failed to load format.")]
    FormatError(#[from] FormatError),

    #[error("Failed to load initial point cloud.")]
    InitialPointCloudError(#[from] DeserializeError),

    #[error("Format not recognized: Only colmap and nerfstudio json are supported.")]
    FormatNotSupported,
}

pub async fn load_dataset(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDataseConfig,
) -> Result<DatasetLoadResult, DatasetError> {
    let mut dataset = colmap::load_dataset(vfs.clone(), load_args).await;

    if dataset.is_none() {
        dataset = nerfstudio::read_dataset(vfs.clone(), load_args).await;
    }

    let Some(dataset) = dataset else {
        return Err(DatasetError::FormatNotSupported);
    };

    let result = dataset?;

    // If there's an initial ply file, override the init stream with that.
    let mut ply_paths: Vec<_> = vfs.files_with_extension("ply").collect();
    ply_paths.sort();

    let main_ply = ply_paths
        .iter()
        .find(|p| p.file_name().is_some_and(|n| n == "init.ply"))
        .or_else(|| ply_paths.last());

    let init_splat = if let Some(main_ply) = main_ply {
        log::info!("Using ply {main_ply:?} as initial point cloud.");
        let reader = vfs
            .reader_at_path(main_ply)
            .await
            .map_err(DeserializeError)?;
        Some(load_splat_from_ply(reader, load_args.subsample_points).await?)
    } else {
        result.init_splat
    };

    Ok(DatasetLoadResult {
        init_splat,
        dataset: result.dataset,
        warnings: result.warnings,
    })
}


/// Pre-built index for efficient mask file lookups.
/// Replaces per-image O(n) scans of all VFS files with O(1) HashMap lookups.
pub(crate) struct MaskIndex {
    /// Maps lowercased stem → Vec of mask entries
    entries: HashMap<String, Vec<MaskEntry>>,
}

struct MaskEntry {
    path: PathBuf,
    /// Lowercased directory components after "masks/" (excluding filename)
    dir_subpath: Vec<String>,
}

impl MaskIndex {
    /// Build the mask index by scanning all VFS files once (O(n)).
    /// Subsequent lookups via `find` are O(1) amortized.
    pub(crate) fn build(vfs: &BrushVfs) -> Self {
        let mut entries: HashMap<String, Vec<MaskEntry>> = HashMap::new();

        for candidate in vfs.iter_files() {
            let Some(stem) = candidate.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };

            // Only consider files in a "masks" directory.
            let components: Vec<_> = candidate.components().collect();
            let masks_idx = components
                .iter()
                .position(|c| c.as_os_str().eq_ignore_ascii_case("masks"));

            let Some(masks_idx) = masks_idx else {
                continue;
            };

            // Extract directory subpath after "masks/" (excluding filename).
            let dir_subpath: Vec<String> = components[masks_idx + 1..components.len() - 1]
                .iter()
                .filter_map(|c| c.as_os_str().to_str())
                .map(|s| s.to_lowercase())
                .collect();

            entries
                .entry(stem.to_lowercase())
                .or_default()
                .push(MaskEntry {
                    path: candidate.to_path_buf(),
                    dir_subpath,
                });
        }

        Self { entries }
    }

    /// Find a mask file for the given image path.
    /// Matches by stem/name/mask-stem (case-insensitive) and verifies
    /// the directory structure after "masks/" matches the image's directory.
    pub(crate) fn find(&self, path: &Path) -> Option<&Path> {
        let search_name = path.file_name()?.to_str()?.to_lowercase();
        let search_stem = path.file_stem()?.to_str()?.to_lowercase();
        let search_mask = format!("{search_stem}.mask");

        let path_dir: Vec<String> = path
            .parent()?
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .map(|s| s.to_lowercase())
            .collect();

        for search_key in [&search_name, &search_stem, &search_mask] {
            if let Some(candidates) = self.entries.get(search_key) {
                for entry in candidates {
                    if path_dir.ends_with(&entry.dir_subpath) {
                        return Some(&entry.path);
                    }
                }
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    // ─── Helper: simulate the OLD O(n) per-lookup mask scan ───
    fn find_mask_path_old<'a>(vfs: &'a BrushVfs, path: &'a Path) -> Option<&'a Path> {
        let search_name = path.file_name()?;
        let search_stem = path.file_stem()?;
        let mut search_mask = search_stem.to_owned();
        search_mask.push(".mask");
        let search_mask = search_mask;

        vfs.iter_files().find(|candidate| {
            let Some(stem) = candidate.file_stem() else {
                return false;
            };
            if stem.eq_ignore_ascii_case(search_name)
                || stem.eq_ignore_ascii_case(search_stem)
                || stem.eq_ignore_ascii_case(&search_mask)
            {
                let masks_idx = candidate
                    .components()
                    .position(|c| c.as_os_str().eq_ignore_ascii_case("masks"));
                masks_idx.is_some_and(|idx| {
                    let candidate_components: Vec<_> = candidate.components().collect();
                    let path_dir_components: Vec<_> =
                        path.parent().unwrap().components().collect();
                    let mask_dir_subpath =
                        &candidate_components[idx + 1..candidate_components.len() - 1];
                    path_dir_components.ends_with(mask_dir_subpath)
                })
            } else {
                false
            }
        })
    }

    // ─── Helper: build a VFS with N images + N masks ───
    fn build_large_vfs(n: usize) -> (BrushVfs, Vec<PathBuf>) {
        let mut paths = Vec::with_capacity(n * 2);
        let mut image_paths = Vec::with_capacity(n);
        for i in 0..n {
            let img = PathBuf::from(format!("images/img_{i:06}.png"));
            let mask = PathBuf::from(format!("masks/img_{i:06}.png"));
            image_paths.push(img.clone());
            paths.push(img);
            paths.push(mask);
        }
        (BrushVfs::create_test_vfs(paths), image_paths)
    }

    // ═══════════════════════════════════════════════════════════
    //  Correctness tests (existing, migrated to MaskIndex)
    // ═══════════════════════════════════════════════════════════

    #[test]
    fn test_find_mask() {
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/img.png"),
            PathBuf::from("masks/img.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/img.png")),
            Some(Path::new("masks/img.png"))
        );
        // Different extensions are ok.
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/img.jpeg"),
            PathBuf::from("masks/img.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/img.jpeg")),
            Some(Path::new("masks/img.png"))
        );
    }

    #[test]
    fn test_find_mask_formats() {
        // Test img.png.mask format
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/foo.png"),
            PathBuf::from("masks/foo.png.mask"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/foo.png")),
            Some(Path::new("masks/foo.png.mask"))
        );

        // Test img.mask.png format
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/bar.jpeg"),
            PathBuf::from("masks/bar.mask.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/bar.jpeg")),
            Some(Path::new("masks/bar.mask.png"))
        );
    }

    #[test]
    fn test_find_nested_dirs() {
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/foo/bar/img.png"),
            PathBuf::from("masks/foo/bar/img.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/foo/bar/img.png")),
            Some(Path::new("masks/foo/bar/img.png"))
        );
        // Should not match wrong subpath
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/baz/img.png"),
            PathBuf::from("masks/foo/img.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(index.find(Path::new("images/baz/img.png")), None);
    }

    #[test]
    fn test_find_case_insensitive() {
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/IMG.PNG"),
            PathBuf::from("masks/img.png"),
        ]);
        let index = MaskIndex::build(&vfs);
        assert_eq!(
            index.find(Path::new("images/IMG.PNG")),
            Some(Path::new("masks/img.png"))
        );
    }

    // ═══════════════════════════════════════════════════════════
    //  Correctness equivalence: MaskIndex vs old linear scan
    // ═══════════════════════════════════════════════════════════

    #[test]
    fn test_mask_index_matches_old_behavior_at_scale() {
        // Build a VFS with 500 images + 500 masks and verify every
        // lookup produces the same result as the old linear scan.
        let (vfs, image_paths) = build_large_vfs(500);
        let index = MaskIndex::build(&vfs);

        for img_path in &image_paths {
            let new_result = index.find(img_path);
            let old_result = find_mask_path_old(&vfs, img_path);
            assert_eq!(
                new_result, old_result,
                "Mismatch for {}: new={:?}, old={:?}",
                img_path.display(),
                new_result,
                old_result
            );
        }
    }

    #[test]
    fn test_mask_index_matches_old_nested_dirs() {
        // Verify equivalence with nested directory structures.
        let mut paths = Vec::new();
        let mut image_paths = Vec::new();
        for i in 0..200 {
            let subdir = format!("sub{}", i % 5);
            let img = PathBuf::from(format!("images/{subdir}/img_{i:04}.png"));
            let mask = PathBuf::from(format!("masks/{subdir}/img_{i:04}.png"));
            image_paths.push(img.clone());
            paths.push(img);
            paths.push(mask);
        }
        let vfs = BrushVfs::create_test_vfs(paths);
        let index = MaskIndex::build(&vfs);

        for img_path in &image_paths {
            let new_result = index.find(img_path);
            let old_result = find_mask_path_old(&vfs, img_path);
            assert_eq!(
                new_result, old_result,
                "Nested dir mismatch for {}",
                img_path.display()
            );
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  Performance: MaskIndex (O(1) lookup) vs old scan (O(n))
    // ═══════════════════════════════════════════════════════════

    #[test]
    fn test_mask_index_perf_vs_old() {
        // With 2000 files: old approach does 1000 * 2000 = 2M comparisons,
        // new approach does O(1000) lookups after O(2000) build.
        let n = 1000;
        let (vfs, image_paths) = build_large_vfs(n);

        // ── Time the OLD approach: N linear scans ──
        let start_old = Instant::now();
        for img_path in &image_paths {
            let _ = find_mask_path_old(&vfs, img_path);
        }
        let elapsed_old = start_old.elapsed();

        // ── Time the NEW approach: build index + N lookups ──
        let start_new = Instant::now();
        let index = MaskIndex::build(&vfs);
        for img_path in &image_paths {
            let _ = index.find(img_path);
        }
        let elapsed_new = start_new.elapsed();

        let speedup = elapsed_old.as_secs_f64() / elapsed_new.as_secs_f64().max(1e-9);

        eprintln!(
            "MaskIndex perf (n={n}): old={elapsed_old:?}, new={elapsed_new:?}, speedup={speedup:.1}x"
        );

        // The indexed approach should be significantly faster at n=1000.
        // Even conservatively, we expect at least 2x speedup.
        assert!(
            speedup > 2.0,
            "MaskIndex should be faster than linear scan at n={n}. \
             old={elapsed_old:?}, new={elapsed_new:?}, speedup={speedup:.1}x"
        );
    }

    // ═══════════════════════════════════════════════════════════
    //  Scaling: verify MaskIndex is O(n) not O(n²)
    // ═══════════════════════════════════════════════════════════

    #[test]
    fn test_mask_index_scales_linearly() {
        // Measure build+lookup at two scales and verify the ratio is linear.
        let n_small = 500;
        let n_large = 5000;

        let (vfs_small, imgs_small) = build_large_vfs(n_small);
        let start = Instant::now();
        let idx = MaskIndex::build(&vfs_small);
        for p in &imgs_small {
            let _ = idx.find(p);
        }
        let elapsed_small = start.elapsed();

        let (vfs_large, imgs_large) = build_large_vfs(n_large);
        let start = Instant::now();
        let idx = MaskIndex::build(&vfs_large);
        for p in &imgs_large {
            let _ = idx.find(p);
        }
        let elapsed_large = start.elapsed();

        let scale_factor = n_large as f64 / n_small as f64; // 10x
        let time_ratio = elapsed_large.as_secs_f64() / elapsed_small.as_secs_f64().max(1e-9);

        eprintln!(
            "MaskIndex scaling: n={n_small} -> {elapsed_small:?}, n={n_large} -> {elapsed_large:?}, \
             scale={scale_factor}x, time_ratio={time_ratio:.1}x"
        );

        // O(n) scaling: time_ratio should be ~scale_factor (10x).
        // O(n²) would give ~100x. Allow up to 25x for overhead.
        assert!(
            time_ratio < scale_factor * 2.5,
            "MaskIndex scales worse than O(n): expected <{:.0}x, got {time_ratio:.1}x. \
             This suggests O(n²) regression.",
            scale_factor * 2.5
        );
    }

    // ═══════════════════════════════════════════════════════════
    //  Performance: image index (HashMap) vs old files_ending_in
    // ═══════════════════════════════════════════════════════════

    #[test]
    fn test_image_index_perf_vs_files_ending_in() {
        // Simulate the old find_img approach (files_ending_in per image)
        // vs the new HashMap index approach used in colmap.rs.
        let n = 1000;
        let mut paths = Vec::with_capacity(n);
        let mut names = Vec::with_capacity(n);
        for i in 0..n {
            let name = format!("img_{i:06}.png");
            paths.push(PathBuf::from(format!("images/{name}")));
            names.push(name);
        }
        let vfs = BrushVfs::create_test_vfs(paths);

        // ── OLD: files_ending_in per image (O(n) per call = O(n²) total) ──
        let start_old = Instant::now();
        for name in &names {
            let lower = name.to_lowercase();
            let _found: Option<&Path> = vfs
                .files_ending_in(&lower)
                .filter(|p| !p.iter().any(|f| f == "masks"))
                .min();
        }
        let elapsed_old = start_old.elapsed();

        // ── NEW: build HashMap once, O(1) per lookup ──
        let start_new = Instant::now();
        let img_index: HashMap<String, Vec<PathBuf>> = {
            let mut index: HashMap<String, Vec<PathBuf>> = HashMap::new();
            for path in vfs.iter_files() {
                if path.iter().any(|f| f == "masks") {
                    continue;
                }
                if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
                    index
                        .entry(fname.to_lowercase())
                        .or_default()
                        .push(path.to_path_buf());
                }
            }
            for v in index.values_mut() {
                v.sort();
            }
            index
        };
        for name in &names {
            let _found = img_index.get(&name.to_lowercase()).and_then(|v| v.first());
        }
        let elapsed_new = start_new.elapsed();

        let speedup = elapsed_old.as_secs_f64() / elapsed_new.as_secs_f64().max(1e-9);

        eprintln!(
            "Image index perf (n={n}): old={elapsed_old:?}, new={elapsed_new:?}, speedup={speedup:.1}x"
        );

        assert!(
            speedup > 2.0,
            "Image index should be faster than files_ending_in at n={n}. \
             old={elapsed_old:?}, new={elapsed_new:?}, speedup={speedup:.1}x"
        );
    }

    #[test]
    fn test_image_index_correctness_vs_old() {
        // Verify that the HashMap index returns the same path as files_ending_in.
        let n = 300;
        let mut paths = Vec::with_capacity(n);
        let mut names = Vec::with_capacity(n);
        for i in 0..n {
            let name = format!("img_{i:04}.png");
            paths.push(PathBuf::from(format!("images/{name}")));
            names.push(name);
        }
        let vfs = BrushVfs::create_test_vfs(paths);

        // Build new index
        let mut img_index: HashMap<String, Vec<PathBuf>> = HashMap::new();
        for path in vfs.iter_files() {
            if path.iter().any(|f| f == "masks") {
                continue;
            }
            if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
                img_index
                    .entry(fname.to_lowercase())
                    .or_default()
                    .push(path.to_path_buf());
            }
        }
        for v in img_index.values_mut() {
            v.sort();
        }

        for name in &names {
            let lower = name.to_lowercase();
            let old_result: Option<&Path> = vfs
                .files_ending_in(&lower)
                .filter(|p| !p.iter().any(|f| f == "masks"))
                .min();
            let new_result = img_index.get(&lower).and_then(|v| v.first());

            // Compare: both should find the same path
            match (old_result, new_result) {
                (Some(old), Some(new)) => {
                    assert_eq!(
                        old,
                        new.as_path(),
                        "Image index mismatch for '{name}': old={old:?}, new={new:?}"
                    );
                }
                (None, None) => {}
                _ => {
                    panic!(
                        "Image index presence mismatch for '{name}': old={old_result:?}, new={new_result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_image_index_scales_linearly() {
        // Compare timing at n=500 vs n=5000 for the NEW approach only.
        // O(n) means ~10x time for 10x data. O(n²) means ~100x.
        fn measure_new(n: usize) -> std::time::Duration {
            let mut paths = Vec::with_capacity(n);
            let mut names = Vec::with_capacity(n);
            for i in 0..n {
                let name = format!("img_{i:06}.png");
                paths.push(PathBuf::from(format!("images/{name}")));
                names.push(name);
            }
            let vfs = BrushVfs::create_test_vfs(paths);

            let start = Instant::now();
            let mut index: HashMap<String, Vec<PathBuf>> = HashMap::new();
            for path in vfs.iter_files() {
                if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
                    index
                        .entry(fname.to_lowercase())
                        .or_default()
                        .push(path.to_path_buf());
                }
            }
            for v in index.values_mut() {
                v.sort();
            }
            for name in &names {
                let _ = index.get(&name.to_lowercase());
            }
            start.elapsed()
        }

        let t_small = measure_new(500);
        let t_large = measure_new(5000);
        let ratio = t_large.as_secs_f64() / t_small.as_secs_f64().max(1e-9);

        eprintln!(
            "Image index scaling: n=500 -> {t_small:?}, n=5000 -> {t_large:?}, ratio={ratio:.1}x"
        );

        // 10x data should take <25x time (O(n)). O(n²) would be ~100x.
        assert!(
            ratio < 25.0,
            "Image index scales worse than O(n): ratio={ratio:.1}x (expected <25x for 10x data)"
        );
    }
}
