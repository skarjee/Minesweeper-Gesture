from __future__ import annotations

import random
from collections import deque

import cv2
import mediapipe as mp
import numpy as np


ROWS = 10
COLS = 12
MINES = 18
CELL_SIZE = 48
HEADER_HEIGHT = 150
BOARD_WIDTH = COLS * CELL_SIZE
BOARD_HEIGHT = ROWS * CELL_SIZE
WINDOW_WIDTH = BOARD_WIDTH
WINDOW_HEIGHT = BOARD_HEIGHT + HEADER_HEIGHT
CURSOR_SMOOTHING = 0.35
MAX_NO_FACE_FRAMES = 30
PREVIEW_WIDTH = 200
PREVIEW_HEIGHT = 140

NUMBER_COLORS = {
    1: (255, 0, 0),
    2: (0, 160, 0),
    3: (0, 0, 220),
    4: (160, 0, 160),
    5: (0, 120, 180),
    6: (140, 140, 0),
    7: (30, 30, 30),
    8: (90, 90, 90),
}


class Minesweeper:
    def __init__(self, rows: int, cols: int, mines_count: int) -> None:
        self.rows = rows
        self.cols = cols
        self.mines_count = mines_count
        self.mines = np.zeros((rows, cols), dtype=bool)
        self.revealed = np.zeros((rows, cols), dtype=bool)
        self.flagged = np.zeros((rows, cols), dtype=bool)
        self.neighbor_counts = np.zeros((rows, cols), dtype=np.int8)
        self.game_over = False
        self.won = False
        self._place_mines()
        self._compute_neighbor_counts()

    def _place_mines(self) -> None:
        cells = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        for r, c in random.sample(cells, k=self.mines_count):
            self.mines[r, c] = True

    def _compute_neighbor_counts(self) -> None:
        for row in range(self.rows):
            for col in range(self.cols):
                if self.mines[row, col]:
                    continue
                count = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols and self.mines[nr, nc]:
                            count += 1
                self.neighbor_counts[row, col] = count

    def toggle_flag(self, row: int, col: int) -> None:
        if self.game_over or self.revealed[row, col]:
            return
        self.flagged[row, col] = not self.flagged[row, col]

    def reveal(self, row: int, col: int) -> None:
        if self.game_over or self.flagged[row, col] or self.revealed[row, col]:
            return
        if self.mines[row, col]:
            self.revealed[row, col] = True
            self.revealed[self.mines] = True
            self.game_over = True
            self.won = False
            return

        queue: deque[tuple[int, int]] = deque([(row, col)])
        while queue:
            r, c = queue.popleft()
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                continue
            if self.revealed[r, c] or self.flagged[r, c]:
                continue
            self.revealed[r, c] = True
            if self.neighbor_counts[r, c] == 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        queue.append((r + dr, c + dc))

        self._check_win()

    def _check_win(self) -> None:
        non_mine_cells_revealed = np.all(self.revealed | self.mines)
        if non_mine_cells_revealed:
            self.game_over = True
            self.won = True


def is_finger_extended(landmarks: list, tip_idx: int, pip_idx: int, margin: float = 0.02) -> bool:
    return landmarks[tip_idx].y < landmarks[pip_idx].y - margin


def classify_gesture(landmarks: list) -> str | None:
    index_up = is_finger_extended(landmarks, 8, 6)
    middle_up = is_finger_extended(landmarks, 12, 10)
    ring_up = is_finger_extended(landmarks, 16, 14)
    pinky_up = is_finger_extended(landmarks, 20, 18)

    wrist = landmarks[0]
    fingertip_distances = [
        np.hypot(landmarks[i].x - wrist.x, landmarks[i].y - wrist.y) for i in (8, 12, 16, 20)
    ]
    fist = (
        not index_up
        and not middle_up
        and not ring_up
        and not pinky_up
        and max(fingertip_distances) < 0.32
    )
    peace = index_up and middle_up and (not ring_up) and (not pinky_up)

    if peace:
        return "peace"
    if fist:
        return "fist"
    return None


def draw_game(
    game: Minesweeper,
    hover_row: int,
    hover_col: int,
    cursor_pos: tuple[int, int],
    gesture: str | None,
    no_face_frames: int,
    camera_preview: np.ndarray | None,
) -> np.ndarray:
    canvas = np.full((WINDOW_HEIGHT, WINDOW_WIDTH, 3), 25, dtype=np.uint8)

    cv2.putText(
        canvas,
        f"Gesture: {gesture or '-'}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Peace = flag | Fist = reveal | R = reset | Q/Esc = quit",
        (12, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    if game.game_over:
        status = "You won! Press R to restart." if game.won else "Boom! You hit a mine. Press R to restart."
        status_color = (80, 220, 80) if game.won else (50, 80, 255)
    else:
        flags = int(game.flagged.sum())
        status = f"Mines: {game.mines_count}   Flags: {flags}"
        status_color = (255, 220, 160)
    cv2.putText(
        canvas,
        status,
        (12, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if no_face_frames > 0:
        frames_left = max(0, MAX_NO_FACE_FRAMES - no_face_frames)
        cv2.putText(
            canvas,
            f"No face detected. Auto-exit in {frames_left} frame(s).",
            (12, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (90, 90, 255),
            2,
            cv2.LINE_AA,
        )

    if camera_preview is not None:
        preview = cv2.resize(camera_preview, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
        px = WINDOW_WIDTH - PREVIEW_WIDTH - 8
        py = 5
        canvas[py : py + PREVIEW_HEIGHT, px : px + PREVIEW_WIDTH] = preview
        cv2.rectangle(canvas, (px, py), (px + PREVIEW_WIDTH, py + PREVIEW_HEIGHT), (255, 255, 255), 2)

    for row in range(game.rows):
        for col in range(game.cols):
            x1 = col * CELL_SIZE
            y1 = HEADER_HEIGHT + row * CELL_SIZE
            x2 = x1 + CELL_SIZE
            y2 = y1 + CELL_SIZE

            if game.revealed[row, col]:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (210, 210, 210), -1)
                if game.mines[row, col]:
                    cv2.circle(
                        canvas,
                        ((x1 + x2) // 2, (y1 + y2) // 2),
                        CELL_SIZE // 5,
                        (30, 30, 220),
                        -1,
                    )
                else:
                    count = int(game.neighbor_counts[row, col])
                    if count > 0:
                        color = NUMBER_COLORS.get(count, (20, 20, 20))
                        cv2.putText(
                            canvas,
                            str(count),
                            (x1 + CELL_SIZE // 3, y1 + int(CELL_SIZE * 0.7)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
            else:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 110, 110), -1)
                if game.flagged[row, col]:
                    cv2.putText(
                        canvas,
                        "F",
                        (x1 + CELL_SIZE // 3, y1 + int(CELL_SIZE * 0.7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (30, 30, 255),
                        2,
                        cv2.LINE_AA,
                    )

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 60, 60), 1)

    hx1 = hover_col * CELL_SIZE
    hy1 = HEADER_HEIGHT + hover_row * CELL_SIZE
    hx2 = hx1 + CELL_SIZE
    hy2 = hy1 + CELL_SIZE
    cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (0, 255, 255), 3)

    cx, cy = cursor_pos
    draw_y = HEADER_HEIGHT + cy
    cv2.circle(canvas, (cx, draw_y), 11, (0, 255, 255), 2)
    cv2.line(canvas, (cx - 12, draw_y), (cx + 12, draw_y), (0, 255, 255), 1)
    cv2.line(canvas, (cx, draw_y - 12), (cx, draw_y + 12), (0, 255, 255), 1)

    return canvas


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    mp_hands = mp.solutions.hands
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils

    game = Minesweeper(ROWS, COLS, MINES)
    cursor = np.array([BOARD_WIDTH / 2, BOARD_HEIGHT / 2], dtype=np.float32)
    last_action_gesture: str | None = None
    no_face_frames = 0

    with mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands, mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.6,
    ) as face_detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            hand_results = hands.process(rgb)
            face_results = face_detector.process(rgb)

            if face_results.detections:
                no_face_frames = 0
            else:
                no_face_frames += 1
                if no_face_frames >= MAX_NO_FACE_FRAMES:
                    print("No face detected in camera frame. Exiting game.")
                    break

            gesture: str | None = None
            if hand_results.multi_hand_landmarks:
                hand_landmarks = hand_results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                index_tip = hand_landmarks.landmark[8]
                target_x = int(np.clip(index_tip.x * BOARD_WIDTH, 0, BOARD_WIDTH - 1))
                target_y = int(np.clip(index_tip.y * BOARD_HEIGHT, 0, BOARD_HEIGHT - 1))
                target = np.array([target_x, target_y], dtype=np.float32)
                cursor = (1.0 - CURSOR_SMOOTHING) * cursor + CURSOR_SMOOTHING * target

                gesture = classify_gesture(hand_landmarks.landmark)
            else:
                last_action_gesture = None

            cursor_x = int(np.clip(cursor[0], 0, BOARD_WIDTH - 1))
            cursor_y = int(np.clip(cursor[1], 0, BOARD_HEIGHT - 1))
            hover_col = min(COLS - 1, cursor_x // CELL_SIZE)
            hover_row = min(ROWS - 1, cursor_y // CELL_SIZE)

            if gesture in {"peace", "fist"} and gesture != last_action_gesture and not game.game_over:
                if gesture == "peace":
                    game.toggle_flag(hover_row, hover_col)
                elif gesture == "fist":
                    game.reveal(hover_row, hover_col)
                last_action_gesture = gesture
            elif gesture is None:
                last_action_gesture = None

            display = draw_game(
                game=game,
                hover_row=hover_row,
                hover_col=hover_col,
                cursor_pos=(cursor_x, cursor_y),
                gesture=gesture,
                no_face_frames=no_face_frames,
                camera_preview=frame,
            )
            cv2.imshow("Gesture Minesweeper", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                game = Minesweeper(ROWS, COLS, MINES)
                last_action_gesture = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
