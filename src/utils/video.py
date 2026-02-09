from typing import List, Optional
import cv2
import numpy as np


class VideoReader:
    def __init__(self, path: str):
        self.path = path
        self.cap = None
        self._frame_count = 0
        self._fps = 0
        self._width = 0
        self._height = 0
        
    def open(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video: {self.path}")
        self._frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, *args):
        self.close()
        
    def __iter__(self):
        if self.cap is None:
            self.open()
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame
            
    def read_all(self) -> List[np.ndarray]:
        frames = []
        for frame in self:
            frames.append(frame)
        return frames
    
    def read_frame(self, index: int):
        if self.cap is None:
            self.open()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    @property
    def frame_count(self) -> int:
        return self._frame_count
    
    @property
    def fps(self) -> float:
        return self._fps
    
    @property
    def dimensions(self):
        return (self._width, self._height)
    
    @property
    def duration_seconds(self) -> float:
        return self._frame_count / self._fps if self._fps > 0 else 0


class VideoWriter:
    def __init__(self, path: str, fps: float = 30.0, size = (1920, 1080), codec: str = "mp4v"):
        self.path = path
        self.fps = fps
        self.size = size
        self.codec = codec
        self.writer = None
        
    def open(self):
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(self.path, fourcc, self.fps, self.size)
        
    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, *args):
        self.close()
        
    def write(self, frame: np.ndarray):
        if self.writer is None:
            self.open()
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)
        
    def write_frames(self, frames: List[np.ndarray]):
        for frame in frames:
            self.write(frame)
