import cv2
import numpy as np
import math

#=============================================
# 라이다 구역 설정
# angle_min=0°, increment=1°/포인트 기준
# 전방이 0°(인덱스 0)이고 반시계 방향으로 증가
#=============================================
FRONT_START, FRONT_END           =   0,  10   # 전방  0°~10°
FRONT_REAR_START, FRONT_REAR_END = 350, 360   # 전방 350°~360° (0° 반대편)
LEFT_START,  LEFT_END            =  80, 100   # 좌측  80°~100°
RIGHT_START, RIGHT_END           = 260, 280   # 우측  260°~280°

# 거리 임계값 (m)
STOP_DIST  = 0.25   # 전방 정지
SLOW_DIST  = 0.50   # 전방 감속
SIDE_DIST  = 0.35   # 측면 회피

# 속도 설정
SPEED_NORMAL = 5
SPEED_SLOW   = 3
SPEED_STOP   = 0

# 측면 회피 조향 보정값
AVOID_ANGLE = 20


class TrafficCone:

    #=============================================
    # 라이다 유틸: 구역 내 최솟값 반환 (두 구역 합산 가능)
    #=============================================
    def _min_range(self, lidar_ranges, start, end, start2=None, end2=None):
        if lidar_ranges is None:
            return float('inf')
        data = [
            d for d in lidar_ranges[start:end]
            if math.isfinite(d) and d > 0.01
        ]
        if start2 is not None:
            data += [
                d for d in lidar_ranges[start2:end2]
                if math.isfinite(d) and d > 0.01
            ]
        return min(data) if data else float('inf')

    #=============================================
    # 라이다 기반 장애물 판단 → (조향 보정값, 속도)
    #=============================================
    def lidar_decision(self, lidar_ranges):
        # 전방: 0°~10° + 350°~360° 합산
        front = self._min_range(lidar_ranges,
                                FRONT_START, FRONT_END,
                                FRONT_REAR_START, FRONT_REAR_END)
        left  = self._min_range(lidar_ranges, LEFT_START,  LEFT_END)
        right = self._min_range(lidar_ranges, RIGHT_START, RIGHT_END)

        print(f"[LIDAR] front={front:.2f}  left={left:.2f}  right={right:.2f}")

        # 1순위: 전방 정지
        if front < STOP_DIST:
            print("[LIDAR] → 전방 정지")
            return 0, SPEED_STOP

        # 2순위: 전방 감속
        if front < SLOW_DIST:
            print("[LIDAR] → 전방 감속")
            return 0, SPEED_SLOW

        # 3순위: 측면 회피
        left_close  = left  < SIDE_DIST
        right_close = right < SIDE_DIST

        if left_close and right_close:
            print("[LIDAR] → 양쪽 장애물, 정지")
            return 0, SPEED_STOP
        elif left_close:
            print(f"[LIDAR] → 좌측 장애물 회피 (+{AVOID_ANGLE}°)")
            return AVOID_ANGLE, SPEED_SLOW
        elif right_close:
            print(f"[LIDAR] → 우측 장애물 회피 (-{AVOID_ANGLE}°)")
            return -AVOID_ANGLE, SPEED_SLOW

        return 0, SPEED_NORMAL

    #=============================================
    # 카메라 기반 콘 추종 → 조향각
    #=============================================
    def _cone_angle(self, image):

        h, w = image.shape[:2]

        # 아래쪽 절반만 사용
        roi = image[h//2:, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv,
            np.array([5, 100, 100]),
            np.array([25, 255, 255])
        )

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cv2.imshow("mask", mask)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        center_x = w // 2

        MIN_AREA = 300

        valid = [
            c for c in contours
            if cv2.contourArea(c) > MIN_AREA
        ]

        if not valid:
            print("[CONE] 검출 없음")
            return 0

        # 면적 큰 순서 정렬
        valid = sorted(
            valid,
            key=cv2.contourArea,
            reverse=True
        )

        # 가장 큰 2개만 사용
        valid = valid[:2]

        cx_list = []

        for c in valid:

            M = cv2.moments(c)

            if M["m00"] > 0:

                cx = int(M["m10"] / M["m00"])

                cx_list.append(cx)

                x, y, ww, hh = cv2.boundingRect(c)

                cv2.rectangle(
                    roi,
                    (x, y),
                    (x + ww, y + hh),
                    (0, 255, 0),
                    2
                )

        if len(cx_list) == 1:

            cx = cx_list[0]

            if cx < center_x:
                angle = 20
                print(f"[CONE] 왼쪽 콘만 검출 -> {angle}")

            else:
                angle = -20
                print(f"[CONE] 오른쪽 콘만 검출 -> {angle}")

            return angle

        cx_list.sort()

        left_x = cx_list[0]
        right_x = cx_list[1]

        target_x = (left_x + right_x) // 2

        error = target_x - center_x

        angle = max(-50, min(50, error * 0.20))

        print(
            f"[CONE] left={left_x} "
            f"right={right_x} "
            f"target={target_x} "
            f"error={error} "
            f"angle={angle:.1f}"
        )

        cv2.line(
            roi,
            (center_x, 0),
            (center_x, roi.shape[0]),
            (255, 0, 0),
            2
        )

        cv2.circle(
            roi,
            (target_x, roi.shape[0] // 2),
            5,
            (0, 0, 255),
            -1
        )

        return angle
        

    #=============================================
    # 통합 판단 → (최종 조향각, 속도)
    #=============================================
    def get_control(self, image, lidar_ranges):
        
        cone_angle               = self._cone_angle(image)
        lidar_correction, speed  = self.lidar_decision(lidar_ranges)

        angle = max(-50, min(50, cone_angle + lidar_correction))
        
        return angle, speed