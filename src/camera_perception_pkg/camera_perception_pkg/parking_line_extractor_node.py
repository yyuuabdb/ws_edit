import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy

from cv_bridge import CvBridge

from std_msgs.msg import Float32
from interfaces_pkg.msg import DetectionArray
from .lib import camera_perception_func_lib as CPFL

#---------------Variable Setting---------------
SUB_TOPIC_NAME = "detections"
PUB_TOPIC_NAME = "pl2_position"

SHOW_IMAGE = True

# ★ 튜닝 포인트 ★
# 거리 기준으로 사용할 주차선 클래스
TARGET_CLASS = 'pl2'
#----------------------------------------------


class ParkingLineExtractor(Node):
    def __init__(self):
        super().__init__('parking_line_extractor_node')

        self.sub_topic  = self.declare_parameter('sub_detection_topic', SUB_TOPIC_NAME).value
        self.pub_topic  = self.declare_parameter('pub_topic', PUB_TOPIC_NAME).value
        self.show_image = self.declare_parameter('show_image', SHOW_IMAGE).value

        self.cv_bridge = CvBridge()

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.subscriber = self.create_subscription(
            DetectionArray, self.sub_topic,
            self.yolov8_detections_callback, self.qos_profile)

        self.publisher = self.create_publisher(
            Float32, self.pub_topic, self.qos_profile)

        self.get_logger().info("pl2 거리 추출 노드 시작")

    def yolov8_detections_callback(self, detection_msg: DetectionArray):
        if len(detection_msg.detections) == 0:
            return

        has_target = any(d.class_name == TARGET_CLASS for d in detection_msg.detections)
        if not has_target:
            return

        edge_image = CPFL.draw_edges(detection_msg, cls_name=TARGET_CLASS, color=255)

        roi_image = edge_image

        if self.show_image:
            cv2.imshow('pl2_edge', edge_image)
            cv2.waitKey(1)

        roi_image = cv2.convertScaleAbs(roi_image)

        ys, xs = np.nonzero(roi_image)
        if len(xs) < 10:
            return

        pl2_x = float(np.mean(xs))

        msg = Float32()
        msg.data = pl2_x
        self.publisher.publish(msg)

        self.get_logger().info(f"[pl2] x위치={pl2_x:.0f}px")


def main(args=None):
    rclpy.init(args=args)
    node = ParkingLineExtractor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n\nshutdown\n\n")
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()