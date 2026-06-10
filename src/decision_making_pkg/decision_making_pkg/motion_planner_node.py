import rclpy
import math
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy

from std_msgs.msg import String, Bool
from interfaces_pkg.msg import PathPlanningResult, DetectionArray, MotionCommand

#---------------Variable Setting---------------
SUB_DETECTION_TOPIC_NAME      = "detections"
SUB_PATH_TOPIC_NAME           = "path_planning_result"
SUB_TRAFFIC_LIGHT_TOPIC_NAME  = "yolov8_traffic_light_info"
SUB_LIDAR_OBSTACLE_TOPIC_NAME = "lidar_obstacle_info"
PUB_TOPIC_NAME                = "topic_control_signal"
PUB_LANE_SWITCH_TOPIC_NAME    = "target_lane"

TIMER = 0.1

# ================================================================
# ★ 튜닝 포인트 ★
# ================================================================
OBSTACLE_CLASSES = ['road-objects']

OBSTACLE_AVOID_THRESHOLD     = 200000
TRAFFIC_LIGHT_SLOW_THRESHOLD = 100000  # 감속 시작
TRAFFIC_LIGHT_STOP_THRESHOLD = 170000  # 정지
CROSSWALK_AREA_THRESHOLD     = 60000   # 횡단보도 직진 시작
CROSSWALK_DURATION           = 20      # 횡단보도 직진 시간 (3초)
AVOIDING_DURATION            = 70      # 7.0초
DEPART_DURATION              = 35      # 출발 후 직진 1.5초
AVOID_SPEED                  = 100
SLOW_SPEED                   = 100
NORMAL_SPEED                 = 210
CAR_CENTER_X                 = 320
CAR_CENTER_Y                 = 179
LOOKAHEAD_IDX                = 85
STEERING_GAIN                = 9.0

LANE1 = 'lane1'
LANE2 = 'lane2'
# ================================================================

STATE_NORMAL    = "NORMAL"
STATE_AVOIDING  = "AVOIDING"
STATE_WAITING   = "WAITING"
STATE_DEPARTING = "DEPARTING"
STATE_CROSSWALK = "CROSSWALK"


class MotionPlanningNode(Node):
    def __init__(self):
        super().__init__('motion_planner_node')

        self.sub_detection_topic      = self.declare_parameter('sub_detection_topic', SUB_DETECTION_TOPIC_NAME).value
        self.sub_path_topic           = self.declare_parameter('sub_lane_topic', SUB_PATH_TOPIC_NAME).value
        self.sub_traffic_light_topic  = self.declare_parameter('sub_traffic_light_topic', SUB_TRAFFIC_LIGHT_TOPIC_NAME).value
        self.sub_lidar_obstacle_topic = self.declare_parameter('sub_lidar_obstacle_topic', SUB_LIDAR_OBSTACLE_TOPIC_NAME).value
        self.pub_topic                = self.declare_parameter('pub_topic', PUB_TOPIC_NAME).value
        self.timer_period             = self.declare_parameter('timer', TIMER).value

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.detection_data     = None
        self.path_data          = None
        self.traffic_light_data = None
        self.lidar_data         = None

        self.steering_command    = 0
        self.left_speed_command  = 0
        self.right_speed_command = 0

        self.state             = STATE_NORMAL
        self.avoid_counter     = 0
        self.depart_counter    = 0
        self.crosswalk_counter = 0
        self.current_lane      = LANE2

        self.detection_sub     = self.create_subscription(DetectionArray,     self.sub_detection_topic,      self.detection_callback,     self.qos_profile)
        self.path_sub          = self.create_subscription(PathPlanningResult, self.sub_path_topic,           self.path_callback,          self.qos_profile)
        self.traffic_light_sub = self.create_subscription(String,             self.sub_traffic_light_topic,  self.traffic_light_callback, self.qos_profile)
        self.lidar_sub         = self.create_subscription(Bool,               self.sub_lidar_obstacle_topic, self.lidar_callback,         self.qos_profile)

        self.publisher       = self.create_publisher(MotionCommand, self.pub_topic,             self.qos_profile)
        self.lane_switch_pub = self.create_publisher(String,        PUB_LANE_SWITCH_TOPIC_NAME, self.qos_profile)

        self.timer = self.create_timer(self.timer_period, self.timer_callback)

        self.get_logger().info("MotionPlanningNode 시작")
        self._publish_lane(LANE2)

    # ── Callback ──────────────────────────────────────────────────────

    def detection_callback(self, msg: DetectionArray):
        self.detection_data = msg

    def path_callback(self, msg: PathPlanningResult):
        self.path_data = list(zip(msg.x_points, msg.y_points))

    def traffic_light_callback(self, msg: String):
        self.traffic_light_data = msg

    def lidar_callback(self, msg: Bool):
        self.lidar_data = msg

    # ── 감지 헬퍼 ─────────────────────────────────────────────────────

    def _max_area_of(self, class_names):
        if self.detection_data is None:
            return 0.0
        max_area = 0.0
        for detection in self.detection_data.detections:
            if detection.class_name in class_names:
                area = detection.bbox.size.x * detection.bbox.size.y
                if area > max_area:
                    max_area = area
        return max_area

    def _is_detected(self, class_name):
        if self.detection_data is None:
            return False
        for detection in self.detection_data.detections:
            if detection.class_name == class_name:
                return True
        return False

    # ── 차선 전환 ─────────────────────────────────────────────────────

    def _publish_lane(self, lane: str):
        if self.current_lane != lane:
            self.current_lane = lane
            msg = String()
            msg.data = lane
            self.lane_switch_pub.publish(msg)
            self.get_logger().warn(f">>> 차선 전환: {lane}")

    # ── 경로 추종 조향 계산 ───────────────────────────────────────────

    def _follow_path(self):
        if self.path_data is None or len(self.path_data) < 10:
            self.steering_command = 0
            return

        idx = min(LOOKAHEAD_IDX, len(self.path_data) - 1)
        lookahead_x = self.path_data[idx][0]
        lookahead_y = self.path_data[idx][1]

        dx = lookahead_x - CAR_CENTER_X
        dy = CAR_CENTER_Y - lookahead_y

        if dy == 0:
            angle = 0.0
        else:
            angle = math.atan2(dx, dy)

        steering = angle * STEERING_GAIN
        steering = max(-7.0, min(7.0, steering))
        self.steering_command = int(round(steering))

    # ── 메인 제어 루프 ────────────────────────────────────────────────

    def timer_callback(self):

        red_area       = self._max_area_of(['traffic_light_red'])
        crosswalk_area = self._max_area_of(['crosswalk'])

        if red_area > 0:
            self.get_logger().info(f"[신호등] red_area={red_area:.0f}")

        # ═══ STATE_WAITING: 빨간불 정지 대기 ═══
        if self.state == STATE_WAITING:
            if self._is_detected('traffic_light_non_red'):
                self.state          = STATE_DEPARTING
                self.depart_counter = DEPART_DURATION
                self.get_logger().warn(">>> 신호 바뀜 → 1.5초 직진 출발!")
            else:
                self.steering_command    = 0
                self.left_speed_command  = 0
                self.right_speed_command = 0
                self._publish_and_log(STATE_WAITING)
                return

        # ═══ STATE_DEPARTING: 출발 직진 1.5초 ═══
        if self.state == STATE_DEPARTING:
            self.depart_counter -= 1
            if self.depart_counter <= 0:
                self.state = STATE_NORMAL
                self.get_logger().info(">>> 직진 완료 → 정상 주행!")
            else:
                self.steering_command    = 0
                self.left_speed_command  = NORMAL_SPEED
                self.right_speed_command = NORMAL_SPEED
                self._publish_and_log(STATE_DEPARTING)
                return

        # ═══ STATE_CROSSWALK: 횡단보도 3초 직진 ═══
        if self.state == STATE_CROSSWALK:
            self.crosswalk_counter -= 1
            if self.crosswalk_counter <= 0:
                self.state = STATE_NORMAL
                self.get_logger().info(">>> 횡단보도 직진 완료 → 정상 주행!")
            else:
                self.steering_command    = 0
                self.left_speed_command  = NORMAL_SPEED
                self.right_speed_command = NORMAL_SPEED
                self._publish_and_log(STATE_CROSSWALK)
                return

        # ═══ STATE_AVOIDING: 회피 중 ═══
        if self.state == STATE_AVOIDING:
            self.left_speed_command  = AVOID_SPEED
            self.right_speed_command = AVOID_SPEED
            self._follow_path()
            self.avoid_counter -= 1

            if self.avoid_counter <= 0:
                self.state = STATE_NORMAL
                self.get_logger().info(">>> 회피 완료 → 정상 주행")

            self._publish_and_log(STATE_AVOIDING)
            return

        # ═══ STATE_NORMAL: 정상 주행 ═══

        # 1) 빨간불 → 정지 (최우선)
        if red_area >= TRAFFIC_LIGHT_STOP_THRESHOLD:
            self.state = STATE_WAITING
            self.steering_command    = 0
            self.left_speed_command  = 0
            self.right_speed_command = 0
            self.get_logger().warn(">>> 빨간불 → 정지!")
            self._publish_and_log(STATE_WAITING)
            return

        # 2) 횡단보도 → 3초 직진
        if crosswalk_area >= CROSSWALK_AREA_THRESHOLD:
            self.state             = STATE_CROSSWALK
            self.crosswalk_counter = CROSSWALK_DURATION
            self.get_logger().warn(f">>> 횡단보도 감지 (area={crosswalk_area:.0f}) → 3초 직진!")
            self.steering_command    = 0
            self.left_speed_command  = NORMAL_SPEED
            self.right_speed_command = NORMAL_SPEED
            self._publish_and_log(STATE_CROSSWALK)
            return

        # 3) 장애물 감지 → 차선 전환
        obs_area = self._max_area_of(OBSTACLE_CLASSES)
        if obs_area >= OBSTACLE_AVOID_THRESHOLD:
            self.get_logger().info(
                f"[장애물 감지] area={obs_area:.0f}px² 현재차선={self.current_lane}")

            if self.current_lane == LANE2:
                self._publish_lane(LANE1)
                self.get_logger().warn(">>> lane2 장애물 → lane1으로 이동!")
            else:
                self._publish_lane(LANE2)
                self.get_logger().warn(">>> lane1 장애물 → lane2로 이동!")

            self.state         = STATE_AVOIDING
            self.avoid_counter = AVOIDING_DURATION
            self._publish_and_log(STATE_AVOIDING)
            return

        # 4) 빨간불 감속
        speed = SLOW_SPEED if red_area >= TRAFFIC_LIGHT_SLOW_THRESHOLD else NORMAL_SPEED
        self.left_speed_command  = speed
        self.right_speed_command = speed
        self._follow_path()
        self._publish_and_log(STATE_NORMAL)

    # ── Helper ────────────────────────────────────────────────────────

    def _publish_and_log(self, tag: str):
        self.get_logger().info(
            f"[{tag}] lane={self.current_lane} "
            f"steering={self.steering_command:+d} "
            f"L={self.left_speed_command} R={self.right_speed_command}"
        )
        with open("log.txt", 'a') as f:
            f.write(f"[{tag}] lane={self.current_lane} steering={self.steering_command}\n")
        msg = MotionCommand()
        msg.steering    = self.steering_command
        msg.left_speed  = self.left_speed_command
        msg.right_speed = self.right_speed_command
        self.publisher.publish(msg)


def main(args=None):
    with open("log.txt", "w") as f:
        f.write("")
    rclpy.init(args=args)
    node = MotionPlanningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n\nshutdown\n\n")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()