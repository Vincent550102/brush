//! Performance simulation at 50,000-image scale.
//!
//! Tests each stage of the data loading pipeline with synthetic data
//! to identify bottlenecks and estimate real-world timings.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use brush_vfs::BrushVfs;

// ═══════════════════════════════════════════════════════════════
//  Helpers
// ═══════════════════════════════════════════════════════════════

/// Build a VFS with `n` images + `n` masks (flat structure).
fn build_flat_vfs(n: usize) -> (BrushVfs, Vec<PathBuf>) {
    let mut paths = Vec::with_capacity(n * 2);
    let mut image_paths = Vec::with_capacity(n);
    for i in 0..n {
        let img = PathBuf::from(format!("images/IMG_{i:06}.jpg"));
        let mask = PathBuf::from(format!("masks/IMG_{i:06}.png"));
        image_paths.push(img.clone());
        paths.push(img);
        paths.push(mask);
    }
    (BrushVfs::create_test_vfs(paths), image_paths)
}

/// Build a VFS with `n` images + `n` masks spread across subdirectories.
fn build_nested_vfs(n: usize, n_subdirs: usize) -> (BrushVfs, Vec<PathBuf>) {
    let mut paths = Vec::with_capacity(n * 2);
    let mut image_paths = Vec::with_capacity(n);
    for i in 0..n {
        let subdir = format!("scene_{:03}", i % n_subdirs);
        let img = PathBuf::from(format!("images/{subdir}/IMG_{i:06}.jpg"));
        let mask = PathBuf::from(format!("masks/{subdir}/IMG_{i:06}.png"));
        image_paths.push(img.clone());
        paths.push(img);
        paths.push(mask);
    }
    (BrushVfs::create_test_vfs(paths), image_paths)
}

/// Simulate the OLD find_img: files_ending_in per image (O(n) per call).
fn old_find_img<'a>(vfs: &'a BrushVfs, name: &str) -> Option<&'a Path> {
    let name = name.to_lowercase();
    vfs.files_ending_in(&name)
        .filter(|p| !p.iter().any(|f| f == "masks"))
        .min()
}

/// Simulate the OLD find_mask_path: linear scan per image (O(n) per call).
fn old_find_mask_path<'a>(vfs: &'a BrushVfs, path: &'a Path) -> Option<&'a Path> {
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
                let path_dir_components: Vec<_> = path.parent().unwrap().components().collect();
                let mask_dir_subpath =
                    &candidate_components[idx + 1..candidate_components.len() - 1];
                path_dir_components.ends_with(mask_dir_subpath)
            })
        } else {
            false
        }
    })
}

/// NEW image index: build HashMap once.
fn build_image_index(vfs: &BrushVfs) -> HashMap<String, Vec<PathBuf>> {
    let mut index: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for path in vfs.iter_files() {
        if path.iter().any(|f| f == "masks") {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            index
                .entry(name.to_lowercase())
                .or_default()
                .push(path.to_path_buf());
        }
    }
    for v in index.values_mut() {
        v.sort();
    }
    index
}

/// NEW mask index (re-implemented here since MaskIndex is pub(crate)).
struct MaskEntry {
    path: PathBuf,
    dir_subpath: Vec<String>,
}

struct MaskIndex {
    entries: HashMap<String, Vec<MaskEntry>>,
}

impl MaskIndex {
    fn build(vfs: &BrushVfs) -> Self {
        let mut entries: HashMap<String, Vec<MaskEntry>> = HashMap::new();
        for candidate in vfs.iter_files() {
            let Some(stem) = candidate.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let components: Vec<_> = candidate.components().collect();
            let masks_idx = components
                .iter()
                .position(|c| c.as_os_str().eq_ignore_ascii_case("masks"));
            let Some(masks_idx) = masks_idx else {
                continue;
            };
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

    fn find(&self, path: &Path) -> Option<&Path> {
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

// ═══════════════════════════════════════════════════════════════
//  Stage 1: VFS construction at scale
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_vfs_construction_50k() {
    let sizes = [1_000, 5_000, 10_000, 50_000];

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 1: VFS Construction (create_test_vfs)        ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    let mut prev_elapsed = None;
    for &n in &sizes {
        let start = Instant::now();
        let _vfs = build_flat_vfs(n);
        let elapsed = start.elapsed();

        let ratio_str = if let Some(prev) = prev_elapsed {
            let ratio: f64 = elapsed.as_secs_f64() / prev;
            format!("{ratio:.1}x vs prev")
        } else {
            "baseline".to_string()
        };

        eprintln!("║  n={n:>6}: {elapsed:>12?}  ({ratio_str})");
        prev_elapsed = Some(elapsed.as_secs_f64());
    }
    eprintln!("╚══════════════════════════════════════════════════════╝");
}

// ═══════════════════════════════════════════════════════════════
//  Stage 2: Image index (HashMap) build + lookup at 50k
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_image_index_50k() {
    let n = 50_000;
    let (vfs, image_paths) = build_flat_vfs(n);

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 2: Image Index — {n} images                ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    // Build index
    let start = Instant::now();
    let img_index = build_image_index(&vfs);
    let build_time = start.elapsed();
    eprintln!("║  Index build:         {build_time:>12?}");

    // All lookups
    let start = Instant::now();
    let mut found = 0usize;
    for img in &image_paths {
        let name = img.file_name().unwrap().to_str().unwrap().to_lowercase();
        if img_index.get(&name).and_then(|v| v.first()).is_some() {
            found += 1;
        }
    }
    let lookup_time = start.elapsed();
    let per_lookup = lookup_time.as_nanos() as f64 / n as f64;
    eprintln!("║  {n} lookups:         {lookup_time:>12?}  ({per_lookup:.0} ns/lookup)");
    eprintln!("║  Found:                {found}/{n}");

    let total = build_time + lookup_time;
    eprintln!("║  Total (build+lookup): {total:>12?}");
    eprintln!("╚══════════════════════════════════════════════════════╝");

    assert_eq!(found, n);
    assert!(
        total.as_secs() < 5,
        "Total should be under 5s, got {total:?}"
    );
}

// ═══════════════════════════════════════════════════════════════
//  Stage 3: Mask index build + lookup at 50k
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_mask_index_50k() {
    let n = 50_000;
    let (vfs, image_paths) = build_flat_vfs(n);

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 3: Mask Index — {n} images                 ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    let start = Instant::now();
    let mask_index = MaskIndex::build(&vfs);
    let build_time = start.elapsed();
    eprintln!("║  Index build:         {build_time:>12?}");

    let start = Instant::now();
    let mut found = 0usize;
    for img in &image_paths {
        if mask_index.find(img).is_some() {
            found += 1;
        }
    }
    let lookup_time = start.elapsed();
    let per_lookup = lookup_time.as_nanos() as f64 / n as f64;
    eprintln!("║  {n} lookups:         {lookup_time:>12?}  ({per_lookup:.0} ns/lookup)");
    eprintln!("║  Found:                {found}/{n}");

    let total = build_time + lookup_time;
    eprintln!("║  Total (build+lookup): {total:>12?}");
    eprintln!("╚══════════════════════════════════════════════════════╝");

    assert_eq!(found, n);
    assert!(
        total.as_secs() < 5,
        "Total should be under 5s, got {total:?}"
    );
}

// ═══════════════════════════════════════════════════════════════
//  Stage 4: OLD approach at small scale + extrapolation to 50k
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_old_approach_extrapolation() {
    // Running old O(n²) at 50k would take ages. Measure at smaller scales
    // and extrapolate.
    let sizes = [100, 500, 1_000, 2_000];

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 4: OLD O(n²) — measured + extrapolation      ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");
    eprintln!("║  --- find_img (files_ending_in) ---                  ║");

    let mut img_timings: Vec<(usize, f64)> = Vec::new();
    for &n in &sizes {
        let (vfs, image_paths) = build_flat_vfs(n);
        let names: Vec<String> = image_paths
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
            .collect();

        let start = Instant::now();
        for name in &names {
            let _ = old_find_img(&vfs, name);
        }
        let elapsed = start.elapsed();
        let ms = elapsed.as_secs_f64() * 1000.0;
        img_timings.push((n, ms));
        eprintln!("║  n={n:>5}: {ms:>10.2} ms");
    }

    // Quadratic extrapolation: t(N) ≈ t(n) * (N/n)²
    let (n_ref, t_ref) = img_timings.last().unwrap();
    let extrapolated_50k_img = t_ref * (50_000.0 / *n_ref as f64).powi(2);
    let extrapolated_50k_img_min = extrapolated_50k_img / 60_000.0;
    eprintln!("║  Extrapolated 50k:  {extrapolated_50k_img:.0} ms ({extrapolated_50k_img_min:.1} minutes)");

    eprintln!("║                                                      ║");
    eprintln!("║  --- find_mask_path (iter_files scan) ---             ║");

    let mut mask_timings: Vec<(usize, f64)> = Vec::new();
    for &n in &sizes {
        let (vfs, image_paths) = build_flat_vfs(n);

        let start = Instant::now();
        for img in &image_paths {
            let _ = old_find_mask_path(&vfs, img);
        }
        let elapsed = start.elapsed();
        let ms = elapsed.as_secs_f64() * 1000.0;
        mask_timings.push((n, ms));
        eprintln!("║  n={n:>5}: {ms:>10.2} ms");
    }

    let (n_ref, t_ref) = mask_timings.last().unwrap();
    let extrapolated_50k_mask = t_ref * (50_000.0 / *n_ref as f64).powi(2);
    let extrapolated_50k_mask_min = extrapolated_50k_mask / 60_000.0;
    eprintln!("║  Extrapolated 50k:  {extrapolated_50k_mask:.0} ms ({extrapolated_50k_mask_min:.1} minutes)");

    eprintln!("╚══════════════════════════════════════════════════════╝");

    // Verify quadratic growth pattern (ratio between n and 2n should be ~4x)
    if img_timings.len() >= 2 {
        let (_, t1) = img_timings[img_timings.len() - 2]; // n=1000
        let (_, t2) = img_timings[img_timings.len() - 1]; // n=2000
        let ratio = t2 / t1.max(0.001);
        eprintln!("  Image lookup growth ratio (2x data): {ratio:.1}x (expect ~4x for O(n²))");
        // Should be roughly 4x for quadratic
        assert!(
            ratio > 2.5,
            "Old image lookup should show quadratic growth, got {ratio:.1}x"
        );
    }
}

// ═══════════════════════════════════════════════════════════════
//  Stage 5: NEW vs OLD side-by-side comparison
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_new_vs_old_side_by_side() {
    let n = 2_000;
    let (vfs, image_paths) = build_flat_vfs(n);

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 5: NEW vs OLD side-by-side (n={n})          ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    // OLD image lookup
    let names: Vec<String> = image_paths
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
        .collect();
    let start = Instant::now();
    for name in &names {
        let _ = old_find_img(&vfs, name);
    }
    let old_img_time = start.elapsed();

    // NEW image lookup
    let start = Instant::now();
    let img_index = build_image_index(&vfs);
    for name in &names {
        let _ = img_index.get(&name.to_lowercase()).and_then(|v| v.first());
    }
    let new_img_time = start.elapsed();

    let img_speedup = old_img_time.as_secs_f64() / new_img_time.as_secs_f64().max(1e-9);
    eprintln!("║  Image lookup:                                      ║");
    eprintln!("║    OLD: {old_img_time:>12?}                              ║");
    eprintln!("║    NEW: {new_img_time:>12?}  ({img_speedup:.0}x faster)");

    // OLD mask lookup
    let start = Instant::now();
    for img in &image_paths {
        let _ = old_find_mask_path(&vfs, img);
    }
    let old_mask_time = start.elapsed();

    // NEW mask lookup
    let start = Instant::now();
    let mask_index = MaskIndex::build(&vfs);
    for img in &image_paths {
        let _ = mask_index.find(img);
    }
    let new_mask_time = start.elapsed();

    let mask_speedup = old_mask_time.as_secs_f64() / new_mask_time.as_secs_f64().max(1e-9);
    eprintln!("║  Mask lookup:                                       ║");
    eprintln!("║    OLD: {old_mask_time:>12?}                              ║");
    eprintln!("║    NEW: {new_mask_time:>12?}  ({mask_speedup:.0}x faster)");

    // Extrapolate speedups to 50k
    // OLD scales as O(n²), NEW as O(n). At 50k vs 2k, that's 25x more data.
    // OLD: 25² = 625x slower. NEW: 25x slower.
    // So speedup at 50k ≈ speedup_now * 25
    let projected_img_speedup = img_speedup * 25.0;
    let projected_mask_speedup = mask_speedup * 25.0;
    eprintln!("║                                                      ║");
    eprintln!("║  Projected speedup at 50k images:                    ║");
    eprintln!("║    Image lookup: ~{projected_img_speedup:.0}x faster");
    eprintln!("║    Mask lookup:  ~{projected_mask_speedup:.0}x faster");

    eprintln!("╚══════════════════════════════════════════════════════╝");
}

// ═══════════════════════════════════════════════════════════════
//  Stage 6: Memory estimation at 50k
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_memory_estimation_50k() {
    let n = 50_000;

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 6: Memory estimation at {n} images          ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    // Estimate sizes:
    // Each PathBuf in VFS lookup: ~PathKey(~30 bytes) + PathBuf(~40 bytes) = ~70 bytes
    // With images + masks = 2n entries
    let vfs_entry_bytes = 70;
    let vfs_total = 2 * n * vfs_entry_bytes;

    // Image index: HashMap<String(~20 bytes), Vec<PathBuf(~40 bytes)>>
    // n entries, each ~60 bytes + overhead
    let img_index_bytes = n * 80;

    // Mask index: HashMap<String(~20), Vec<MaskEntry(PathBuf ~40 + Vec<String> ~40)>>
    // n entries, each ~100 bytes + overhead
    let mask_index_bytes = n * 120;

    // Per-image data at runtime (SceneView with LoadImage):
    // Camera ~100 bytes + LoadImage (Arc<VFS> 8 + PathBuf 40 + Option<PathBuf> 48 + config ~16) ≈ 212 bytes
    let scene_view_bytes = n * 212;

    // Actual image data if all loaded (worst case):
    // At max_resolution=256: 256*256*4 = 262,144 bytes per image
    // But the scene loader uses lazy loading with a 6GB cache, so not all at once.
    let per_image_loaded = 256 * 256 * 4;
    let all_images_loaded = n as u64 * per_image_loaded as u64;
    let cache_limit_gb = 6.0;

    eprintln!(
        "║  VFS lookup table:   {:>8.1} MB  ({} entries)",
        vfs_total as f64 / 1e6,
        2 * n
    );
    eprintln!(
        "║  Image index:        {:>8.1} MB",
        img_index_bytes as f64 / 1e6
    );
    eprintln!(
        "║  Mask index:         {:>8.1} MB",
        mask_index_bytes as f64 / 1e6
    );
    eprintln!(
        "║  Scene views:        {:>8.1} MB  (metadata only)",
        scene_view_bytes as f64 / 1e6
    );
    eprintln!("║  ─────────────────────────────────────────────────");
    eprintln!(
        "║  Total metadata:     {:>8.1} MB",
        (vfs_total + img_index_bytes + mask_index_bytes + scene_view_bytes) as f64 / 1e6
    );
    eprintln!("║                                                      ║");
    eprintln!("║  Image pixel data (if all loaded):                    ║");
    eprintln!(
        "║    Per image @256px:   {:>6.1} KB",
        per_image_loaded as f64 / 1e3
    );
    eprintln!(
        "║    All {n} images:  {:>6.1} GB",
        all_images_loaded as f64 / 1e9
    );
    eprintln!("║    Cache limit:         {cache_limit_gb:.1} GB (lazy loader)");
    eprintln!(
        "║    → {:>5.0} images fit in cache simultaneously",
        cache_limit_gb * 1e9 / per_image_loaded as f64
    );
    eprintln!("╚══════════════════════════════════════════════════════╝");
}

// ═══════════════════════════════════════════════════════════════
//  Stage 7: Nested subdirectory stress test at 50k
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_nested_dirs_50k() {
    let n = 50_000;
    let n_subdirs = 100; // 100 subdirectories, 500 images each
    let (vfs, image_paths) = build_nested_vfs(n, n_subdirs);

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 7: Nested dirs ({n_subdirs} subdirs, {n} images)   ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");

    // Image index
    let start = Instant::now();
    let img_index = build_image_index(&vfs);
    let img_build = start.elapsed();

    let start = Instant::now();
    let mut img_found = 0usize;
    for img in &image_paths {
        let name = img.file_name().unwrap().to_str().unwrap().to_lowercase();
        if img_index.get(&name).and_then(|v| v.first()).is_some() {
            img_found += 1;
        }
    }
    let img_lookup = start.elapsed();

    eprintln!("║  Image index build:   {img_build:>12?}");
    eprintln!("║  Image {n} lookups: {img_lookup:>12?}  (found {img_found})");

    // Mask index
    let start = Instant::now();
    let mask_index = MaskIndex::build(&vfs);
    let mask_build = start.elapsed();

    let start = Instant::now();
    let mut mask_found = 0usize;
    for img in &image_paths {
        if mask_index.find(img).is_some() {
            mask_found += 1;
        }
    }
    let mask_lookup = start.elapsed();

    eprintln!("║  Mask index build:    {mask_build:>12?}");
    eprintln!("║  Mask {n} lookups:  {mask_lookup:>12?}  (found {mask_found})");

    let total = img_build + img_lookup + mask_build + mask_lookup;
    eprintln!("║  Total:               {total:>12?}");
    eprintln!("╚══════════════════════════════════════════════════════╝");

    assert_eq!(img_found, n);
    assert_eq!(mask_found, n);
    assert!(
        total.as_secs() < 10,
        "Should complete in <10s, got {total:?}"
    );
}

// ═══════════════════════════════════════════════════════════════
//  Stage 8: Full pipeline scaling analysis
// ═══════════════════════════════════════════════════════════════

#[test]
fn test_scaling_analysis() {
    let sizes = [1_000, 5_000, 10_000, 50_000];

    eprintln!("\n╔══════════════════════════════════════════════════════╗");
    eprintln!("║  Stage 8: NEW approach — full scaling analysis       ║");
    eprintln!("╠══════════════════════════════════════════════════════╣");
    eprintln!("║  n       │ VFS build  │ Img idx    │ Mask idx   │ Total      ║");
    eprintln!("║──────────┼────────────┼────────────┼────────────┼────────────║");

    let mut prev_total: Option<f64> = None;
    for &n in &sizes {
        let start = Instant::now();
        let (vfs, image_paths) = build_flat_vfs(n);
        let vfs_time = start.elapsed();

        let start = Instant::now();
        let img_index = build_image_index(&vfs);
        for img in &image_paths {
            let name = img.file_name().unwrap().to_str().unwrap().to_lowercase();
            let _ = img_index.get(&name);
        }
        let img_time = start.elapsed();

        let start = Instant::now();
        let mask_index = MaskIndex::build(&vfs);
        for img in &image_paths {
            let _ = mask_index.find(img);
        }
        let mask_time = start.elapsed();

        let total = vfs_time + img_time + mask_time;
        let total_ms = total.as_secs_f64() * 1000.0;

        let ratio_str = if let Some(prev) = prev_total {
            let ratio = total_ms / prev;
            format!(" ({ratio:.1}x)")
        } else {
            String::new()
        };

        eprintln!(
            "║  {n:>6}  │ {:>10?} │ {:>10?} │ {:>10?} │ {:>8.1}ms{ratio_str}",
            vfs_time, img_time, mask_time, total_ms
        );

        prev_total = Some(total_ms);
    }

    eprintln!("╚══════════════════════════════════════════════════════╝");
}
