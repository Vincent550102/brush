use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::{DatasetLoadResult, FormatError};
use crate::{
    Dataset,
    config::LoadDataseConfig,
    formats::MaskIndex,
    scene::{LoadImage, SceneView},
};
use brush_render::{
    camera::{self, Camera},
    sh::rgb_to_sh,
};
use brush_serde::{ParseMetadata, SplatData, SplatMessage};
use brush_vfs::BrushVfs;
use itertools::Itertools;
use tokio_with_wasm::alias as tokio_wasm;


pub(crate) async fn load_dataset(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDataseConfig,
) -> Option<Result<DatasetLoadResult, FormatError>> {
    log::info!("Loading colmap dataset");

    let (cam_path, img_path) = if let Some(path) = vfs.files_ending_in("cameras.bin").next() {
        let path = path.parent().expect("unreachable");
        (path.join("cameras.bin"), path.join("images.bin"))
    } else if let Some(path) = vfs.files_ending_in("cameras.txt").next() {
        let path = path.parent().expect("unreachable");
        (path.join("cameras.txt"), path.join("images.txt"))
    } else {
        return None;
    };
    Some(load_dataset_inner(vfs, load_args, cam_path, img_path).await)
}

async fn load_dataset_inner(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDataseConfig,
    cam_path: PathBuf,
    img_path: PathBuf,
) -> Result<DatasetLoadResult, FormatError> {
    let is_binary = cam_path.ends_with("cameras.bin");

    log::info!("Parsing colmap camera info");

    let load_args = load_args.clone();
    let vfs = vfs.clone();

    let vfs_init = vfs.clone();

    // Spawn three tasks
    let dataset = tokio_wasm::spawn(async move {
        let mut cam_file = vfs.reader_at_path(&cam_path).await?;
        let cam_model_data = colmap_reader::read_cameras(&mut cam_file, is_binary).await?;
        let cam_model_data = cam_model_data
            .into_iter()
            .map(|cam| (cam.id, cam))
            .collect::<HashMap<_, _>>();
        let mut img_file = vfs.reader_at_path(&img_path).await?;
        let img_infos = colmap_reader::read_images(&mut img_file, is_binary, false).await?;
        let mut img_info_list = img_infos.into_iter().collect::<Vec<_>>();
        img_info_list.sort_by(|img_a, img_b| img_a.name.cmp(&img_b.name));

        // Build image file index for O(1) lookups, replacing the O(n) per-image
        // find_img scan. Total cost: O(n) once instead of O(n²).
        let img_index: HashMap<String, Vec<PathBuf>> = {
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
            // Sort for deterministic results (original find_img used .min()).
            for paths in index.values_mut() {
                paths.sort();
            }
            index
        };

        // Pre-build mask index for O(1) mask lookups.
        let mask_index = MaskIndex::build(&vfs);

        log::info!("Loading {} images for colmap dataset", img_info_list.len());

        let mut views = Vec::new();
        let mut warnings = Vec::new();

        for img_info in img_info_list
            .iter()
            .step_by(load_args.subsample_frames.unwrap_or(1) as usize)
            .take(load_args.max_frames.unwrap_or(usize::MAX))
        {
            let cam_data = cam_model_data
                .get(&img_info.camera_id)
                .ok_or_else(|| {
                    FormatError::InvalidFormat(format!(
                        "Image '{}' references camera ID {} which doesn't exist in camera data",
                        img_info.name, img_info.camera_id
                    ))
                })?
                .clone();

            // Create a future to handle loading the image.
            let focal = cam_data.focal();
            let fovx = camera::focal_to_fov(focal.0, cam_data.width as u32);
            let fovy = camera::focal_to_fov(focal.1, cam_data.height as u32);
            let center = cam_data.principal_point();
            let center_uv = center / glam::vec2(cam_data.width as f32, cam_data.height as f32);

            // Look up image by name using pre-built index.
            let lookup_name = img_info
                .name
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&img_info.name);
            let find_path = img_index.get(&lookup_name.to_lowercase()).and_then(|paths| {
                if img_info.name.contains('/') || img_info.name.contains('\\') {
                    // Name includes path components - filter by suffix match.
                    let suffix = img_info.name.to_lowercase().replace('\\', "/");
                    paths.iter().find(|p| {
                        let p_lower = p.to_string_lossy().to_lowercase().replace('\\', "/");
                        p_lower.ends_with(&suffix)
                    })
                } else {
                    // Simple filename - take first (sorted, deterministic).
                    paths.first()
                }
            });

            let Some(path) = find_path else {
                warnings.push(format!("Skipped '{}': image file not found", img_info.name));
                continue;
            };
            let path: &Path = path.as_path();

            let mask_path = mask_index.find(path);

            // Convert w2c to c2w.
            let world_to_cam =
                glam::Affine3A::from_rotation_translation(img_info.quat, img_info.tvec);
            let cam_to_world = world_to_cam.inverse();
            let (_, quat, translation) = cam_to_world.to_scale_rotation_translation();

            let camera = Camera::new(translation, quat, fovx, fovy, center_uv);

            if !camera.is_valid() {
                warnings.push(format!(
                    "Skipped '{}': camera contains nan or inf values",
                    img_info.name
                ));
                continue;
            }

            let image = LoadImage::new(
                vfs.clone(),
                path.to_path_buf(),
                mask_path.map(|p| p.to_path_buf()),
                load_args.max_resolution,
                load_args.alpha_mode,
            );

            views.push(SceneView { camera, image });
        }

        let (train_views, eval_views) = views.into_iter().enumerate().partition_map(|(i, v)| {
            if let Some(split) = load_args.eval_split_every
                && i % split == 0
            {
                itertools::Either::Right(v)
            } else {
                itertools::Either::Left(v)
            }
        });

        Result::<_, FormatError>::Ok((Dataset::from_views(train_views, eval_views), warnings))
    });

    let load_args = load_args.clone();

    let init = tokio_wasm::spawn(async move {
        let points_path = { vfs_init.files_ending_in("points3d.txt").next() }
            .or_else(|| vfs_init.files_ending_in("points3d.bin").next())?;
        let is_binary = matches!(
            points_path.extension().and_then(|p| p.to_str()),
            Some("bin")
        );
        // At this point the VFS has said this file exists so just unwrap.
        let mut points_file = vfs_init
            .reader_at_path(points_path)
            .await
            .expect("unreachable");

        let step = load_args.subsample_points.unwrap_or(1) as usize;
        let points_data = colmap_reader::read_points3d(&mut points_file, is_binary, false)
            .await
            .ok()?;

        if points_data.is_empty() {
            return None;
        }

        let positions: Vec<f32> = points_data
            .iter()
            .step_by(step)
            .flat_map(|p| p.xyz.to_array())
            .collect();
        let colors: Vec<f32> = points_data
            .iter()
            .step_by(step)
            .flat_map(|p| {
                let sh = rgb_to_sh(glam::vec3(
                    p.rgb[0] as f32 / 255.0,
                    p.rgb[1] as f32 / 255.0,
                    p.rgb[2] as f32 / 255.0,
                ));
                [sh.x, sh.y, sh.z]
            })
            .collect();

        let n_splats = positions.len() / 3;
        log::info!("Starting from colmap points: {n_splats}");
        let data = SplatData {
            means: positions,
            rotations: None,
            log_scales: None,
            sh_coeffs: Some(colors),
            raw_opacities: None,
        };

        Some(SplatMessage {
            meta: ParseMetadata {
                up_axis: None,
                render_mode: None,
                total_splats: n_splats as u32,
                progress: 1.0,
            },
            data,
        })
    });

    // Wait for all tasks and get results
    let (dataset, init) = tokio::join!(dataset, init);
    let ((dataset, warnings), init_splat) =
        (dataset.expect("Join failed")?, init.expect("Join failed"));

    Ok(DatasetLoadResult {
        init_splat,
        dataset,
        warnings,
    })
}
