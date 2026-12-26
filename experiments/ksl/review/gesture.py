"""촬영 영상에서 실제 동작의 시작과 끝을 버튼으로 고르는 창입니다."""
from datetime import datetime, timezone
import math
import time

from ..common.files import create_json, read_json, sha256_file
from ..common.folders import stamp

SCHEMA = 'gesture-selection-v1'
TICK_MS = 10
PICTURE_SIZE = (1000, 540)


def selection_record(video, video_hash, first, last, total, fps):
    """0부터 센 first, last를 1부터 세는 저장 형식으로 바꿉니다. 끝 프레임을 포함합니다."""
    if not math.isfinite(fps) or fps <= 0 or not 0 <= first <= last < total:
        raise ValueError('선택 구간과 영상 정보를 확인하세요.')
    return {'schema_version': SCHEMA, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'video': str(video.resolve()), 'video_sha256': video_hash, 'video_frames': total, 'fps': fps,
            'frame_interval_1based': [first + 1, last + 1], 'frame_rule': '1부터 시작하며 끝 프레임 포함',
            'interval_seconds': [first / fps, (last + 1) / fps], 'seconds_rule': '시작 이상, 끝 미만',
            'selected_frame_count': last - first + 1, 'selection_method': 'user_visual_buttons',
            'automatic_detection': False, 'original_video_modified': False}


class GestureSelector:
    """화면(tkinter)과 영상 읽기를 잇습니다. 구간은 0부터 세는 번호로 들고 있습니다."""

    def __init__(self, video, video_hash, capture, info, folder):
        self.video = video
        self.video_hash = video_hash
        self.capture = capture
        self.total = info.frames
        self.fps = info.fps
        self.folder = folder
        self.index = self.first = 0
        self.last = self.total - 1
        self.cached = -1
        self.playing = self.selection_only = self.updating = self.closed = False
        self.next_at = 0.0
        self._build()

    def _build(self):
        import tkinter as tk
        from tkinter import ttk
        self.app = app = tk.Tk()
        app.title('수어 동작 구간 선택')
        app.geometry('1100x830')
        app.option_add('*Font', ('맑은 고딕', 11))
        ttk.Label(app, text='1. 시작 장면에서 [시작 지정] → 2. 끝 장면에서 [끝 지정] → 3. [선택 구간 재생] → '
                            '4. [구간 저장]').pack(pady=8)
        ttk.Label(app, text=self.video.name).pack()
        self.display = ttk.Label(app)
        self.display.pack(pady=5)
        self.info = tk.StringVar()
        ttk.Label(app, textvariable=self.info).pack()
        self.slider = ttk.Scale(app, from_=0, to=max(1, self.total - 1), orient='horizontal')
        self.slider.pack(fill='x', padx=25, pady=10)
        buttons = ttk.Frame(app)
        buttons.pack(pady=8)
        self.status = tk.StringVar(value='준비·마무리를 제외하고 실제 동작 경계로 선택하세요.')
        ttk.Label(app, textvariable=self.status, wraplength=1040).pack(pady=8)
        self.slider.configure(command=self.seek)
        for label, command in self._commands():
            ttk.Button(buttons, text=label, command=command).pack(side='left', padx=3)
        app.protocol('WM_DELETE_WINDOW', self.close)

    def _commands(self):
        return [('이전 프레임', lambda: self.step(-1)), ('다음 프레임', lambda: self.step(1)), ('재생 / 정지', self.toggle),
                ('시작 지정', lambda: self.set_boundary('first')), ('끝 지정', lambda: self.set_boundary('last')),
                ('선택 구간 재생', self.play_selection), ('구간 저장', self.save), ('종료', self.close)]

    def run(self):
        self.show(0)
        self.tick()
        self.app.mainloop()

    def show(self, index):
        self.index = max(0, min(self.total - 1, int(index)))
        if self.index != self.cached:
            self._show_picture(self.index)
        self.updating = True
        self.slider.set(self.index)
        self.updating = False
        self.info.set(f'현재 {self.index + 1}/{self.total}번 ({self.index / self.fps:.2f}초)  |  '
                      f'선택: {self.first + 1}~{self.last + 1}번, {self.last - self.first + 1}프레임')

    def _show_picture(self, index):
        import cv2
        from PIL import Image, ImageTk
        if index != self.cached + 1 or self.cached < 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError(f'{index + 1}번 프레임을 읽지 못했습니다.')
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail(PICTURE_SIZE)
        photo = ImageTk.PhotoImage(image)
        self.display.configure(image=photo)
        self.display.image = photo  # 참조를 남기지 않으면 tkinter가 그림을 지웁니다.
        self.cached = index

    def seek(self, value):
        if not self.updating:
            self.playing = False
            self.show(round(float(value)))

    def step(self, delta):
        self.playing = False
        self.show(self.index + delta)

    def toggle(self):
        self.playing = not self.playing
        self.selection_only = False
        self._schedule_next()

    def play_selection(self):
        self.show(self.first)
        self.selection_only = self.playing = True
        self._schedule_next()

    def _schedule_next(self):
        self.next_at = time.perf_counter() + 1 / self.fps

    def set_boundary(self, which):
        from tkinter import messagebox
        self.playing = False
        if (which == 'first' and self.index > self.last) or (which == 'last' and self.index < self.first):
            messagebox.showerror('구간 확인', '시작은 끝보다 뒤에 올 수 없습니다. 반대쪽 경계를 먼저 변경하세요.')
            return
        setattr(self, which, self.index)
        self.show(self.index)

    def save(self):
        from tkinter import messagebox
        self.playing = False
        try:
            if sha256_file(self.video) != self.video_hash:
                raise ValueError('선택 중 원본 영상이 변경됐습니다.')
            record = selection_record(self.video, self.video_hash, self.first, self.last, self.total, self.fps)
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f'{self.video.stem}_{stamp()}.selection.json'
            create_json(path, record)
            if read_json(path) != record:
                raise ValueError('선택 기록 재읽기 불일치')
            self._report(record, path)
        except Exception as error:
            messagebox.showerror('저장 오류', str(error))

    def _report(self, record, path):
        first, last = record['frame_interval_1based']
        self.status.set(f'저장 완료: {first}~{last}번. 창을 닫고 터미널에서 비교 명령을 실행하세요.')
        print('\n=== 동작 구간 저장 완료 ===')
        print('영상:', self.video)
        print('선택 구간:', record['frame_interval_1based'], '/ 프레임 수:', record['selected_frame_count'])
        print('저장:', path.resolve())
        print('다음: compare_new_video_models.py --latest-selection --truth 실제클래스', flush=True)

    def close(self):
        self.closed = True
        self.playing = False
        self.capture.release()
        self.app.destroy()

    def tick(self):
        """짧은 간격으로 불려, 재생 중이면 다음 프레임을 보여 줍니다."""
        if self.closed:
            return
        if self.playing and time.perf_counter() >= self.next_at:
            if self.index >= (self.last if self.selection_only else self.total - 1):
                self.playing = False
            else:
                self.show(self.index + 1)
                self._schedule_next()
        self.app.after(TICK_MS, self.tick)
