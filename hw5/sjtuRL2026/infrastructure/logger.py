import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np


class Logger:
    def __init__(self, log_dir, n_logged_samples=10, summary_writer=None):
        del summary_writer
        self._log_dir = log_dir
        self._n_logged_samples = n_logged_samples
        self._figure_dir = os.path.join(log_dir, "figures")
        self._video_dir = os.path.join(log_dir, "videos")
        os.makedirs(self._figure_dir, exist_ok=True)
        os.makedirs(self._video_dir, exist_ok=True)
        self._scalar_path = os.path.join(log_dir, "scalar_data.jsonl")
        self._scalar_file = open(self._scalar_path, "a", encoding="utf-8", buffering=1)

        print("########################")
        print("logging outputs to ", log_dir)
        print("########################")

    @staticmethod
    def _safe_name(name):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)

    def log_scalar(self, scalar, name, step_):
        record = {"step": int(step_), "name": name, "value": float(scalar)}
        self._scalar_file.write(json.dumps(record) + "\n")

    def log_scalars(self, scalar_dict, group_name, step, phase):
        for name, scalar in scalar_dict.items():
            self.log_scalar(scalar, f"{group_name}_{phase}/{name}", step)

    def log_image(self, image, name, step):
        assert len(image.shape) == 3
        image = np.asarray(image)
        if image.shape[0] in (1, 3, 4):
            image = np.transpose(image, (1, 2, 0))
        filename = f"{self._safe_name(name)}_{step}.png"
        plt.imsave(os.path.join(self._figure_dir, filename), image.squeeze())

    def log_video(self, video_frames, name, step, fps=10):
        assert len(video_frames.shape) == 5
        filename = f"{self._safe_name(name)}_{step}.npz"
        np.savez_compressed(
            os.path.join(self._video_dir, filename),
            frames=np.asarray(video_frames),
            fps=fps,
        )

    def log_paths_as_videos(
        self, paths, step, max_videos_to_save=2, fps=10, video_title="video"
    ):
        videos = [np.transpose(p["image_obs"], [0, 3, 1, 2]) for p in paths]
        max_videos_to_save = min(max_videos_to_save, len(videos))
        max_length = max(video.shape[0] for video in videos[:max_videos_to_save])
        for i in range(max_videos_to_save):
            if videos[i].shape[0] < max_length:
                padding = np.tile(
                    [videos[i][-1]], (max_length - videos[i].shape[0], 1, 1, 1)
                )
                videos[i] = np.concatenate([videos[i], padding], axis=0)
        self.log_video(
            np.stack(videos[:max_videos_to_save], axis=0),
            video_title,
            step,
            fps=fps,
        )

    def log_figures(self, figures, name, step, phase):
        assert len(figures) > 0
        for index, figure in enumerate(figures):
            self._save_figure(figure, f"{name}_{phase}_{index}", step)

    def log_figure(self, figure, name, step, phase):
        self._save_figure(figure, f"{name}_{phase}", step)

    def _save_figure(self, figure, name, step):
        filename = f"{self._safe_name(name)}_{step}.png"
        figure.savefig(os.path.join(self._figure_dir, filename), bbox_inches="tight")
        plt.close(figure)

    def log_graph(self, array, name, step, phase):
        figure, axis = plt.subplots()
        axis.imshow(array)
        self.log_figure(figure, name, step, phase)

    def dump_scalars(self, log_path=None):
        self.flush()
        output_path = log_path or os.path.join(self._log_dir, "scalar_data.json")
        with open(self._scalar_path, "r", encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
        with open(output_path, "w", encoding="utf-8") as target:
            json.dump(records, target, indent=2)

    def flush(self):
        self._scalar_file.flush()

    def close(self):
        if hasattr(self, "_scalar_file") and not self._scalar_file.closed:
            self._scalar_file.close()

    def __del__(self):
        self.close()
