import os
import time

import cv2 as cv
import mediapipe as mp
import numpy as np

cv.setNumThreads(3)
video = cv.VideoCapture("../assets/plate.mp4")
model = mp.solutions.hands.Hands(False, 1, 1, 0.4, 0.45)
os.makedirs("keys", exist_ok=True)
track = []
lm = []
st = time.time()
for i in range(1000):
    ok, frame = video.read()
    if not ok:
        break
    if i % 15 == 0 or i == 901:
        cv.imwrite(f"keys/{i}.jpg", frame, [1, 97])
    gray = cv.cvtColor(frame[360:960, 1290:2020], cv.COLOR_BGR2GRAY)
    if i == 0:
        ref = gray[105:520, 150:580]
    s = cv.matchTemplate(gray, ref, cv.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv.minMaxLoc(s)

    def off(q):
        return (
            float((q[0] - q[2]) / (2 * q[0] + 2 * q[2] - 4 * q[1] + 1e-10))
            if len(q) == 3
            else 0.0
        )

    track.append(
        [x - 150 + off(s[y, x - 1 : x + 2]), y - 105 + off(s[y - 1 : y + 2, x]), peak]
    )
    if i % 3 == 0:
        patch = cv.resize(frame[:1950, 1890:], (650, 650), interpolation=cv.INTER_AREA)
        result = model.process(cv.cvtColor(patch, cv.COLOR_BGR2RGB))
        if result.multi_hand_landmarks:
            p = np.array(
                [
                    [v.x * 1950 + 1890, v.y * 1950, v.z * 1950]
                    for v in result.multi_hand_landmarks[0].landmark
                ]
            )
        else:
            p = np.full((21, 3), np.nan)
        lm.append(p)
    if i % 90 == 0:
        print(
            i, np.round(track[-1], 2), np.rint(lm[-1][0]), time.time() - st, flush=True
        )
np.save("land.npy", np.array(lm))
np.save("atrack.npy", track)
print(len(track))
