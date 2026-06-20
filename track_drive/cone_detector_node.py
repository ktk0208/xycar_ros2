#!/usr/bin/env python3

import rclpy

from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from cv_bridge import CvBridge

import cv2
import numpy as np


class ConeDetectorNode(Node):

    def __init__(self):

        super().__init__("cone_detector")

        self.bridge = CvBridge()

        self.sub = self.create_subscription(
            Image,
            "/usb_cam/image_raw/front",
            self.cb,
            10
        )

        self.pub = self.create_publisher(
            Float32MultiArray,
            "/cone_centers",
            10
        )

    def cb(self, msg):

        img = self.bridge.imgmsg_to_cv2(
            msg,
            "bgr8"
        )

        h, w = img.shape[:2]

        roi = img[h//2:, :]

        hsv = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2HSV
        )

        lower = np.array(
            [5, 120, 120]
        )

        upper = np.array(
            [25, 255, 255]
        )

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        centers = []

        for c in contours:

            if cv2.contourArea(c) < 300:
                continue

            x, y, ww, hh = cv2.boundingRect(c)

            centers.append(
                (
                    float(x + ww // 2),
                    float(y + hh)
                )
            )

        out = Float32MultiArray()

        out.data = [
            v
            for p in centers
            for v in p
        ]

        self.pub.publish(out)


def main():

    rclpy.init()

    node = ConeDetectorNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()