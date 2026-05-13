import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


# ---------------------------
# Utils
# ---------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------------------------
# Dataset creation
# ---------------------------

def create_lerobot_dataset(repo_name, robot_type, fps, height, width):
    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type=robot_type,
        fps=fps,
        features={
            "observation.images.global": {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.wrist": {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.side": {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["state"],
            },
            "action": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["action"],
            },
        },
        image_writer_threads=16,   # reduced
        image_writer_processes=8, # reduced
    )
    return dataset


# ---------------------------
# Episode processing
# ---------------------------

def process_episode_dir(episode_path, dataset, frame_interval, prompt, img_width, img_height):
    states_path = episode_path / "states" / "states.jsonl"
    videos_dir = episode_path / "videos"

    ep_states = load_jsonl(states_path)

    wrist_video = cv2.VideoCapture(str(videos_dir / "cam_arm_rgb.mp4"))
    global_video = cv2.VideoCapture(str(videos_dir / "cam_global_rgb.mp4"))
    side_video = cv2.VideoCapture(str(videos_dir / "cam_side_rgb.mp4"))

    n_states = len(ep_states)

    for idx in range(frame_interval, n_states, frame_interval):
        ret_w, wrist_image = wrist_video.read()
        ret_g, global_image = global_video.read()
        ret_s, side_image = side_video.read()

        if not ret_w or not ret_g or not ret_s:
            print(f"Frame read failed at {idx}")
            break

        # BGR → RGB
        wrist_image = cv2.cvtColor(wrist_image, cv2.COLOR_BGR2RGB)
        global_image = cv2.cvtColor(global_image, cv2.COLOR_BGR2RGB)
        side_image = cv2.cvtColor(side_image, cv2.COLOR_BGR2RGB)

        # Resize (critical)
        wrist_image = cv2.resize(wrist_image, (img_width, img_height))
        global_image = cv2.resize(global_image, (img_width, img_height))
        side_image = cv2.resize(side_image, (img_width, img_height))

        # Build state/action
        pose = np.concatenate(
            (np.asarray(ep_states[idx]["ee_positions"]),
             [ep_states[idx]["gripper_width"]])
        )

        last_pose = np.concatenate(
            (np.asarray(ep_states[idx - frame_interval]["joint_positions"]),
             [ep_states[idx - frame_interval]["gripper_width"]])
        )

        dataset.add_frame(
            {
                "observation.images.global": global_image,
                "observation.images.wrist": wrist_image,
                "observation.images.side": side_image,
                "observation.state": last_pose.astype(np.float32),
                "action": pose.astype(np.float32),
            },
            task=prompt,
        )

    wrist_video.release()
    global_video.release()
    dataset.save_episode()  # final flush


# ---------------------------
# Main
# ---------------------------

def main(repo_name, raw_dataset, frame_interval=1, overwrite_repo=False):
    assert frame_interval >= 1

    dst_dir = HF_LEROBOT_HOME / repo_name
    if overwrite_repo and dst_dir.exists():
        print(f"Removing existing dataset at {dst_dir}")
        shutil.rmtree(dst_dir)

    task_info_path = raw_dataset / "meta" / "task_info.json"
    with task_info_path.open("r", encoding="utf-8") as f:
        task_info = json.load(f)

    robot_type = task_info["task_desc"]["task_tag"][2]
    video_info = task_info["video_info"]

    fps = float(video_info["fps"])
    prompt = task_info["task_desc"]["prompt"]

    img_width = 1280
    img_height = 720

    dataset = create_lerobot_dataset(
        repo_name=repo_name,
        robot_type=robot_type,
        fps=fps,
        height=img_height,
        width=img_width,
    )

    data_root = raw_dataset / "data"

    for episode_path in data_root.iterdir():
        if not episode_path.is_dir() :
            continue
        print(f"Processing episode: {episode_path.name}")

        process_episode_dir(
            episode_path=episode_path,
            dataset=dataset,
            frame_interval=frame_interval,
            prompt=prompt,
            img_width=img_width,
            img_height=img_height,
        )

    dataset.consolidate(run_compute_stats=False)
    print(f"Done. Dataset saved to: {dst_dir}")


# ---------------------------
# CLI
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-name", required=True)
    parser.add_argument("--raw-dataset", required=True, type=str)
    parser.add_argument("--frame-interval", type=int, default=1)
    parser.add_argument("--overwrite-repo", action="store_true")

    args = parser.parse_args()

    main(
        repo_name=args.repo_name,
        raw_dataset=Path(args.raw_dataset),
        frame_interval=args.frame_interval,
        overwrite_repo=args.overwrite_repo,
    )