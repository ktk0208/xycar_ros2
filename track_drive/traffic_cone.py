import cv2
import numpy as np


class ConeDetector:
    def __init__(self):
        self.roi_ratio = 0.60

    def detect(self, image):
        result = {'left': [], 'right': [], 'all': []}

        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return result

        image = np.array(image, dtype=np.uint8)
        h, w  = image.shape[:2]
        image_center = w // 2

        roi_y = int(h * self.roi_ratio)
        roi   = image[roi_y:h, :].copy()

        if roi.size == 0:
            return result

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        lower_orange = np.array([3,  80, 80])
        upper_orange = np.array([25, 255, 255])
        mask = cv2.inRange(hsv, lower_orange, upper_orange)

        close_kernel = np.ones((15, 15), np.uint8)
        open_kernel  = np.ones((3,   3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  open_kernel,  iterations=1)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        debug_img = image.copy()
        cv2.line(debug_img, (0, roi_y),        (w, roi_y),        (0, 255, 255), 2)
        cv2.line(debug_img, (image_center, 0), (image_center, h), (0, 255, 0),   1)

        roi_height = h - roi_y

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300:
                continue

            x, y, w_c, h_c = cv2.boundingRect(contour)

            if y < roi_height * 0.3:
                continue

            aspect_ratio = h_c / (w_c + 1e-5)
            if aspect_ratio < 0.8 or aspect_ratio > 5.0:
                continue

            hull      = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity  = area / (hull_area + 1e-5)
            if solidity < 0.55:
                continue

            if area > 40000 or w_c > 150:
                continue

            cx = x + w_c // 2
            cy = y + h_c // 2 + roi_y
            result['all'].append((cx, cy))

            cv2.rectangle(debug_img,
                          (x, y + roi_y), (x + w_c, y + h_c + roi_y),
                          (0, 255, 255), 2)
            cv2.putText(debug_img, f"s={solidity:.2f}",
                        (x, y + roi_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # 클러스터링으로 라인 구성
        left_cones, right_cones = self._cluster_into_lines(
            result['all'], image_center
        )
        result['left']  = left_cones
        result['right'] = right_cones

        for cx, cy in left_cones:
            cv2.circle(debug_img, (cx, cy), 10, (255, 0, 0), -1)   # 파랑=왼쪽
        for cx, cy in right_cones:
            cv2.circle(debug_img, (cx, cy), 10, (0, 0, 255), -1)   # 빨강=오른쪽

        mask_full = np.zeros((h, w), dtype=np.uint8)
        mask_full[roi_y:h, :] = mask
        mask_bgr  = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)

        combined = np.hstack([debug_img, mask_bgr])
        cv2.imshow("Cone Detection | Mask", combined)
        cv2.waitKey(1)

        return result

    def _cluster_into_lines(self, cones, image_center,
                             link_dist=250):
        """
        단순 단일 연결 클러스터링 (single-linkage).
        link_dist: 이 거리 이내의 콘끼리 같은 클러스터로 묶음.
                   콘 간격보다 크게 설정하면 라인 전체가 하나로 묶임.
        """
        if len(cones) == 0:
            return [], []

        # ── 클러스터링 ────────────────────────────────────────
        clusters = []   # list of list of (cx, cy)
        used = [False] * len(cones)

        for i, c in enumerate(cones):
            if used[i]:
                continue
            cluster = [c]
            used[i] = True
            # BFS로 link_dist 이내 콘 모두 묶기
            queue = [c]
            while queue:
                cur = queue.pop()
                for j, other in enumerate(cones):
                    if used[j]:
                        continue
                    if np.hypot(cur[0]-other[0], cur[1]-other[1]) < link_dist:
                        used[j] = True
                        cluster.append(other)
                        queue.append(other)
            clusters.append(cluster)

        # ── 클러스터가 1개: 이미지 중앙 기준으로 좌/우 분리 ──
        if len(clusters) == 1:
            cl = clusters[0]
            avg_x = np.mean([p[0] for p in cl])
            if avg_x < image_center:
                return cl, []
            else:
                return [], cl

        # ── 클러스터가 2개 이상: 가장 큰 두 클러스터를 좌/우로 ─
        # 크기 내림차순 정렬
        clusters.sort(key=lambda cl: len(cl), reverse=True)
        c1 = clusters[0]
        c2 = clusters[1]

        avg_x1 = np.mean([p[0] for p in c1])
        avg_x2 = np.mean([p[0] for p in c2])

        if avg_x1 < avg_x2:
            return c1, c2
        else:
            return c2, c1


class ConePlanner:
    def __init__(self, image_width=640, image_height=480):
        self.image_width = image_width
        self.image_height = image_height
        self.image_center = image_width // 2

        self.prev_angle = 0.0

        # 반응 빠르게
        self.smooth_alpha = 0.8

        # 차선 폭 추정 크게
        self.lane_half_width = 250

        self.near_y = int(image_height * 0.85)
        self.far_y = int(image_height * 0.65)

    def _fit_line(self, cones):
        if len(cones) < 2:
            return None

        pts = np.array(cones, dtype=np.float32)

        try:
            vx, vy, x0, y0 = cv2.fitLine(
                pts,
                cv2.DIST_L2,
                0,
                0.01,
                0.01
            )

            return (
                float(vx),
                float(vy),
                float(x0),
                float(y0)
            )

        except Exception:
            return None

    def _x_at_y(self, line, target_y):
        vx, vy, x0, y0 = line

        if abs(vy) < 1e-6:
            return x0

        return x0 + (target_y - y0) * (vx / vy)

    def plan(self, detected):
        left_cones = detected['left']
        right_cones = detected['right']

        print(f"[DETECT] left={len(left_cones)} right={len(right_cones)}")

        left_line = self._fit_line(left_cones)
        right_line = self._fit_line(right_cones)

        lx = (
            self._x_at_y(left_line, self.near_y)
            if left_line else
            (float(left_cones[0][0]) if len(left_cones) == 1 else None)
        )

        rx = (
            self._x_at_y(right_line, self.near_y)
            if right_line else
            (float(right_cones[0][0]) if len(right_cones) == 1 else None)
        )

        # =========================
        # 양쪽 라인 모두 보임
        # =========================
        if lx is not None and rx is not None:

            target_x = (lx + rx) / 2.0

        # =========================
        # 왼쪽 콘만 보임
        # -> 오른쪽으로 강하게
        # =========================
        elif lx is not None:

            target_x = lx + self.lane_half_width

            error = target_x - self.image_center

            raw_angle = error * 0.40

            if raw_angle < 35:
                raw_angle = 35

            angle = (
                self.smooth_alpha * raw_angle
                + (1.0 - self.smooth_alpha) * self.prev_angle
            )

            angle = float(np.clip(angle, -50.0, 50.0))

            self.prev_angle = angle

            print(
                f"[LEFT ONLY] "
                f"lx={lx:.1f} "
                f"target={target_x:.1f} "
                f"angle={angle:.1f}"
            )

            return angle

        # =========================
        # 오른쪽 콘만 보임
        # -> 왼쪽으로 강하게
        # =========================
        elif rx is not None:

            target_x = rx - self.lane_half_width

            error = target_x - self.image_center

            raw_angle = error * 0.40

            if raw_angle > -35:
                raw_angle = -35

            angle = (
                self.smooth_alpha * raw_angle
                + (1.0 - self.smooth_alpha) * self.prev_angle
            )

            angle = float(np.clip(angle, -50.0, 50.0))

            self.prev_angle = angle

            print(
                f"[RIGHT ONLY] "
                f"rx={rx:.1f} "
                f"target={target_x:.1f} "
                f"angle={angle:.1f}"
            )

            return angle

        # =========================
        # 콘 없음
        # =========================
        else:
            print("[PLAN] 콘 없음 → 이전 조향 유지")
            return self.prev_angle * 0.5

        # =========================
        # 일반 주행
        # =========================

        error = target_x - self.image_center

        raw_angle = error * 0.35

        angle = (
            self.smooth_alpha * raw_angle
            + (1.0 - self.smooth_alpha) * self.prev_angle
        )

        angle = float(np.clip(angle, -50.0, 50.0))

        self.prev_angle = angle

        print(
            f"[PLAN] "
            f"L={lx:.1f} "
            f"R={rx:.1f} "
            f"target={target_x:.1f} "
            f"error={error:.1f} "
            f"angle={angle:.1f}"
        )

        return angle
class TrafficCone:
    BASE_SPEED        = 5
    SLOW_SPEED        = 3
    FRONT_DIST_THRESH = 0.8
    FRONT_SLICE       = (170, 190)
    LEFT_SLICE        = (80,  100)
    RIGHT_SLICE       = (260, 280)
    SIDE_CORRECT_GAIN = 5.0
    MAX_ANGLE         = 50.0
    CAM_WEIGHT        = 1.0
    LIDAR_WEIGHT      = 0.0

    def __init__(self):
        self.detector = ConeDetector()
        self.planner  = ConePlanner(image_width=640, image_height=480)

    def _safe_min(self, ranges, start, end):
        vals = [r for r in ranges[start:end]
                if r is not None and np.isfinite(r) and r > 0.0]
        return min(vals) if vals else 999.0

    def _lidar_correction(self, lidar_ranges):
        if lidar_ranges is None:
            return 0.0, self.BASE_SPEED

        front = self._safe_min(lidar_ranges, *self.FRONT_SLICE)
        left  = self._safe_min(lidar_ranges, *self.LEFT_SLICE)
        right = self._safe_min(lidar_ranges, *self.RIGHT_SLICE)

        speed = self.BASE_SPEED
        angle = 0.0

        if front < self.FRONT_DIST_THRESH:
            speed = self.SLOW_SPEED
            angle = -self.SIDE_CORRECT_GAIN if left > right else self.SIDE_CORRECT_GAIN

        angle += (left - right) * self.SIDE_CORRECT_GAIN

        return angle, speed

    def get_control(self, image, lidar_ranges):
        detected  = self.detector.detect(image)
        cam_angle = self.planner.plan(detected)

        lidar_angle, speed = self._lidar_correction(lidar_ranges)

        final_angle = (cam_angle   * self.CAM_WEIGHT +
                       lidar_angle * self.LIDAR_WEIGHT)
        final_angle = float(np.clip(final_angle, -self.MAX_ANGLE, self.MAX_ANGLE))

        print(f"[주행] cam={cam_angle:6.1f} | lidar={lidar_angle:6.1f} "
              f"| final={final_angle:6.1f} | speed={speed}")

        return final_angle, speed