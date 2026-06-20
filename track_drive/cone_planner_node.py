#!/usr/bin/env python3

import rclpy

from rclpy.node import Node

from std_msgs.msg import Float32
from std_msgs.msg import Float32MultiArray


class ConePlannerNode(Node):

    def __init__(self):

        super().__init__("cone_planner")

        self.sub = self.create_subscription(
            Float32MultiArray,
            "/cone_centers",
            self.cb,
            10
        )

        self.pub = self.create_publisher(
            Float32,
            "/cone_angle",
            10
        )

    def cb(self, msg):

        data = msg.data

        if len(data) < 4:

            self.pub.publish(
                Float32(data=0.0)
            )

            return

        pts = [
            (data[i], data[i+1])
            for i in range(
                0,
                len(data),
                2
            )
        ]

        pts.sort(
            key=lambda p: p[1],
            reverse=True
        )

        p1 = pts[0]
        p2 = pts[1]

        center_x = (
            p1[0] + p2[0]
        ) / 2.0

        error = center_x - 320

        angle = error * 0.20

        angle = max(
            -50,
            min(50, angle)
        )

        self.pub.publish(
            Float32(
                data=float(angle)
            )
        )


def main():

    rclpy.init()

    node = ConePlannerNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()