//! Progressive loading tests using real testcase data (testcase/0209-hotel).
//!
//! These tests validate correctness and performance of the optimized O(1)
//! image/mask lookup paths by loading increasing numbers of frames.
//!
//! Test progression:
//!   1. 5 frames   — basic correctness (fast, catches obvious bugs)
//!   2. 30 frames  — moderate load (catches indexing edge cases)
//!   3. 100 frames — larger set (validates mask matching at scale)
//!   4. all frames  — full dataset (validates no regressions)
//!   5. timing      — measures load time to detect O(n²) regressions

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use brush_dataset::config::LoadDataseConfig;
use brush_dataset::load_dataset;
use brush_vfs::BrushVfs;

/// Resolve the testcase directory path relative to workspace root.
fn testcase_dir() -> &'static Path {
    // CARGO_MANIFEST_DIR = crates/brush-dataset
    // testcase is at workspace root: ../../testcase/0209-hotel
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testcase/0209-hotel");
    Path::new(dir)
}

fn default_load_config(max_frames: Option<usize>) -> LoadDataseConfig {
    LoadDataseConfig {
        max_frames,
        max_resolution: 256, // keep small for fast tests
        eval_split_every: None,
        subsample_frames: None,
        subsample_points: Some(10), // subsample points to speed up tests
        alpha_mode: None,
    }
}

/// Helper: load dataset with given config, return (train_view_count, eval_view_count, warnings, elapsed).
async fn load_and_measure(
    max_frames: Option<usize>,
) -> (usize, usize, Vec<String>, std::time::Duration) {
    let dir = testcase_dir();
    assert!(
        dir.exists(),
        "Testcase directory not found: {}. Please ensure testcase/0209-hotel exists.",
        dir.display()
    );

    let vfs = Arc::new(BrushVfs::from_path(dir).await.expect("Failed to create VFS"));
    let config = default_load_config(max_frames);

    let start = Instant::now();
    let result = load_dataset(vfs, &config).await.expect("Failed to load dataset");
    let elapsed = start.elapsed();

    let train_count = result.dataset.train.views.len();
    let eval_count = result
        .dataset
        .eval
        .as_ref()
        .map_or(0, |e| e.views.len());

    (train_count, eval_count, result.warnings, elapsed)
}

// ─── Stage 1: 5 frames — basic correctness ───

#[tokio::test]
async fn test_load_5_frames_correctness() {
    let (train_count, _eval_count, warnings, elapsed) = load_and_measure(Some(5)).await;

    // Should load exactly 5 train views (no eval split configured).
    assert_eq!(train_count, 5, "Expected 5 train views, got {train_count}");

    // Should complete very quickly (< 5 seconds).
    assert!(
        elapsed.as_secs() < 5,
        "Loading 5 frames took too long: {elapsed:?}"
    );

    // Print warnings for diagnostics (some images may not have matching files).
    if !warnings.is_empty() {
        eprintln!("Warnings (5 frames): {warnings:?}");
    }
}

// ─── Stage 2: 30 frames — moderate load ───

#[tokio::test]
async fn test_load_30_frames_correctness() {
    let (train_count, _eval_count, warnings, elapsed) = load_and_measure(Some(30)).await;

    assert_eq!(
        train_count, 30,
        "Expected 30 train views, got {train_count}"
    );

    assert!(
        elapsed.as_secs() < 10,
        "Loading 30 frames took too long: {elapsed:?}"
    );

    if !warnings.is_empty() {
        eprintln!("Warnings (30 frames): {warnings:?}");
    }
}

// ─── Stage 3: 100 frames — larger set ───

#[tokio::test]
async fn test_load_100_frames_correctness() {
    let (train_count, _eval_count, warnings, elapsed) = load_and_measure(Some(100)).await;

    assert_eq!(
        train_count, 100,
        "Expected 100 train views, got {train_count}"
    );

    assert!(
        elapsed.as_secs() < 15,
        "Loading 100 frames took too long: {elapsed:?}"
    );

    if !warnings.is_empty() {
        eprintln!("Warnings (100 frames): {warnings:?}");
    }
}

// ─── Stage 4: All frames — full dataset validation ───

#[tokio::test]
async fn test_load_all_frames() {
    let (train_count, _eval_count, warnings, elapsed) = load_and_measure(None).await;

    // The dataset has 810 images; the colmap binary may reference fewer.
    // We just verify we loaded a reasonable number.
    assert!(
        train_count > 100,
        "Expected >100 train views for full dataset, got {train_count}"
    );

    eprintln!(
        "Full dataset: {train_count} train views loaded in {elapsed:?}"
    );

    if !warnings.is_empty() {
        eprintln!(
            "Warnings (all frames): {} total, first 5: {:?}",
            warnings.len(),
            &warnings[..warnings.len().min(5)]
        );
    }
}

// ─── Stage 5: Performance regression — O(n²) detection ───

#[tokio::test]
async fn test_load_time_scales_linearly() {
    // Load 10 frames and 100 frames, verify the ratio is roughly linear (not quadratic).
    let (_count_10, _, _, elapsed_10) = load_and_measure(Some(10)).await;
    let (_count_100, _, _, elapsed_100) = load_and_measure(Some(100)).await;

    let ratio = elapsed_100.as_secs_f64() / elapsed_10.as_secs_f64().max(0.001);

    eprintln!(
        "Scaling test: 10 frames = {elapsed_10:?}, 100 frames = {elapsed_100:?}, ratio = {ratio:.1}x"
    );

    // With O(n) indexing, 10x more frames should take roughly 10x longer (± overhead).
    // With O(n²), it would be ~100x. We allow up to 30x to account for IO variance.
    assert!(
        ratio < 30.0,
        "Loading time ratio {ratio:.1}x suggests O(n²) regression. \
         10 frames: {elapsed_10:?}, 100 frames: {elapsed_100:?}"
    );
}

// ─── Stage 6: Eval split validation ───

#[tokio::test]
async fn test_eval_split() {
    let dir = testcase_dir();
    let vfs = Arc::new(BrushVfs::from_path(dir).await.expect("Failed to create VFS"));

    let config = LoadDataseConfig {
        max_frames: Some(20),
        max_resolution: 256,
        eval_split_every: Some(5), // every 5th image goes to eval
        subsample_frames: None,
        subsample_points: Some(10),
        alpha_mode: None,
    };

    let result = load_dataset(vfs, &config).await.expect("Failed to load dataset");

    let train_count = result.dataset.train.views.len();
    let eval_count = result.dataset.eval.as_ref().map_or(0, |e| e.views.len());

    // With 20 frames and eval_split_every=5: indices 0,5,10,15 → eval (4),
    // rest → train (16).
    assert_eq!(eval_count, 4, "Expected 4 eval views, got {eval_count}");
    assert_eq!(train_count, 16, "Expected 16 train views, got {train_count}");
    assert_eq!(
        train_count + eval_count,
        20,
        "Total views should equal max_frames"
    );
}

// ─── Stage 7: Subsample frames validation ───

#[tokio::test]
async fn test_subsample_frames() {
    let dir = testcase_dir();
    let vfs = Arc::new(BrushVfs::from_path(dir).await.expect("Failed to create VFS"));

    let config = LoadDataseConfig {
        max_frames: Some(50),
        max_resolution: 256,
        eval_split_every: None,
        subsample_frames: Some(3), // take every 3rd frame
        subsample_points: Some(10),
        alpha_mode: None,
    };

    let result = load_dataset(vfs, &config).await.expect("Failed to load dataset");
    let train_count = result.dataset.train.views.len();

    // With subsample=3 and max_frames=50, we step through the image list
    // taking every 3rd, capped at 50.
    assert!(
        train_count <= 50,
        "Should respect max_frames cap, got {train_count}"
    );
    assert!(
        train_count > 0,
        "Should load at least some frames, got {train_count}"
    );

    eprintln!("Subsample test: loaded {train_count} frames with step=3, max=50");
}

// ─── Stage 8: Init splat (point cloud) validation ───

#[tokio::test]
async fn test_init_splat_loaded() {
    let dir = testcase_dir();
    let vfs = Arc::new(BrushVfs::from_path(dir).await.expect("Failed to create VFS"));

    let config = LoadDataseConfig {
        max_frames: Some(5),
        max_resolution: 256,
        eval_split_every: None,
        subsample_frames: None,
        subsample_points: Some(10),
        alpha_mode: None,
    };

    let result = load_dataset(vfs, &config).await.expect("Failed to load dataset");

    // The testcase has points3D.bin, so init_splat should be Some.
    assert!(
        result.init_splat.is_some(),
        "Expected initial point cloud (points3D.bin exists in testcase)"
    );

    let splat = result.init_splat.unwrap();
    assert!(
        splat.data.means.len() > 0,
        "Point cloud should have at least some points"
    );
    // Points are stored as flat [x,y,z,...], so length must be divisible by 3.
    assert_eq!(
        splat.data.means.len() % 3,
        0,
        "Point positions must be groups of 3 (x,y,z)"
    );

    let n_points = splat.data.means.len() / 3;
    eprintln!("Init splat: {n_points} points loaded (with subsample=10)");
}
