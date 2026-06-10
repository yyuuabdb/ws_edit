import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan

from std_msgs.msg import String, Bool, Float32
from interfaces_pkg.msg import PathPlanningResult, DetectionArray, MotionCommand
from .lib import decision_making_func_lib as DMFL

# --------------- Variable Setting ---------------
SUB_DETECTION_TOPIC_NAME      = "detections"
SUB_PATH_TOPIC_NAME           = "path_planning_result"
SUB_TRAFFIC_LIGHT_TOPIC_NAME  = "yolov8_traffic_light_info"
SUB_LIDAR_OBSTACLE_TOPIC_NAME = "lidar_obstacle_info"
PUB_TOPIC_NAME                = "topic_control_signal"
SUB_LIDAR_NAME                = "lidar_processed"
SUB_PARKING_LINE_TOPIC_NAME   = "pl2_position"
# ------------------------------------------------

TIMER         = 0.1
WAITING_TIME  = 50
ROTATING_TIME = 90
COOLDOWN_TIME = 67
STOP_TIME     = 120

MIN_DISTANCE = 2.54
MAX_DISTANCE = 5.54

MIN_ANGLE_PARAMETER1 = 240
MAX_ANGLE_PARAMETER1 = 270

MIN_ANGLE_PARAMETER2 = 45
MAX_ANGLE_PARAMETER2 = 60

# ================================================================
# ★ 차량 카운트 트리거 튜닝 ★
# ================================================================
IGNORE_TIME        = 50    # 시작 후 180도 무시 시간 (7초)
                           # ★ 첫째 칸 "중간"까지 가는 시간으로 조절
TARGET_CAR_COUNT   = 2     # 몇 번째 차에서 주차 시작할지
SIDE_ANGLE_START   = 175   # 측면 감지 시작 각도
SIDE_ANGLE_END     = 185   # 측면 감지 끝 각도
SIDE_RANGE_MIN     = 1.3   # 측면 감지 최소 거리 (m) - 벽/가까운 물체 제외
SIDE_RANGE_MAX     = 1.9   # 측면 감지 최대 거리 (m) - 1.0~1.9 사이만 차로 인식
SIDE_ON_FRAMES     = 3     # 이 프레임 연속으로 보여야 "등장"으로 인정
SIDE_OFF_FRAMES    = 10     # 이 프레임 연속으로 안 보여야 "사라짐"으로 인정

PAUSE_TIME         = 3     # 차2 감지 후 정차 시간 (0.3초)
STRAIGHT_BACK_TIME = 42    # 직진 방향 후진 시간 (1초) ★ 조절 파라미터
# ================================================================

# ================================================================
# ★ 주차 정지 튜닝 ★
# ================================================================
REVERSE_STOP_RANGE = 1.6   # setting[3] 감지 거리 (m)
FORWARD_AFTER_STOP = 20    # 정차 후 직진 시간 (2초)
# ================================================================

# ================================================================
# ★ pl2 거리 유지 튜닝 ★
# ================================================================
PL2_TARGET_X = 120    # pl2가 화면에서 있어야 할 목표 x 위치 (픽셀)
PL2_GAIN     = 0.05   # 거리 오차(픽셀) → 조향 변환 비율
                      # 선에서 멀어지는 방향으로 꺾으면 -0.05로 부호 변경!
PL2_DEADBAND = 20     # 이 픽셀 이내 오차면 직진
PL2_TIMEOUT  = 10     # 이 횟수(×0.1초) 동안 수신 없으면 조향 0
# ================================================================


class LPFL:

    class StabilityDetector:
        def __init__(self, consec_count=3):
            self._consec_count = consec_count
            self.current_count = 0

        def check_consecutive_detections(self, current_detection, label=True):
            if current_detection == label:
                self.current_count += 1
            if self.current_count >= self._consec_count:
                return label
            else:
                return not label

    @staticmethod
    def detect_object(ranges, start_angle, end_angle, range_min, range_max):
        for angle in range(start_angle, end_angle + 1):
            distance = ranges[angle]
            if range_min <= distance <= range_max:
                with open("log.txt", "a") as f:
                    f.write(f"{angle} : {distance} ")
                return True
        return False

    @staticmethod
    def balanced_factor(ranges, angles=89):
        total_distance = 0
        count          = 0
        for angle in range(angles):
            distance_left  = ranges[270 + angle]
            distance_right = ranges[270 - angle]
            if distance_left != float('inf') and distance_right != float('inf'):
                total_distance += distance_left - distance_right
                count += 1
        if count == 0:
            return 10000
        return total_distance / count, count


class DetectionSetting:
    def __init__(self, start_angle, end_angle, range_min, range_max):
        self.start_angle = start_angle
        self.end_angle   = end_angle
        self.range_min   = range_min
        self.range_max   = range_max


class MotionPlanningNode(Node):

    def __init__(self):
        super().__init__('motion_planner_node')

        self.sub_detection_topic      = self.declare_parameter('sub_detection_topic', SUB_DETECTION_TOPIC_NAME).value
        self.sub_path_topic           = self.declare_parameter('sub_lane_topic', SUB_PATH_TOPIC_NAME).value
        self.sub_traffic_light_topic  = self.declare_parameter('sub_traffic_light_topic', SUB_TRAFFIC_LIGHT_TOPIC_NAME).value
        self.sub_lidar_obstacle_topic = self.declare_parameter('sub_lidar_obstacle_topic', SUB_LIDAR_OBSTACLE_TOPIC_NAME).value
        self.pub_topic                = self.declare_parameter('pub_topic', PUB_TOPIC_NAME).value
        self.lidar_topic              = self.declare_parameter('lidar_topic', SUB_LIDAR_NAME).value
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
        self.lidar_origin_data  = None

        self.steering_command    = 0
        self.left_speed_command  = 0
        self.right_speed_command = 0
        self.min_range           = 10
        self.min_distance        = 10

        self.state   = -1
        self.counter = 0
        self.checker = [False] * 4

        # 차량 카운트 변수
        self.car_count   = 0
        self.side_object = False
        self.on_frames   = 0
        self.off_frames  = 0

        # pl2 거리 유지 변수
        self.pl2_x     = None
        self.slope_age = 999

        self.obstacle_count    = 0
        self.before_isDetected = False

        self.setting = []
        self.setting.append(DetectionSetting(start_angle=SIDE_ANGLE_START, end_angle=SIDE_ANGLE_END,   range_min=SIDE_RANGE_MIN,   range_max=SIDE_RANGE_MAX))
        self.setting.append(DetectionSetting(start_angle=270,              end_angle=271,              range_min=0,                range_max=1.6))
        self.setting.append(DetectionSetting(start_angle=200,              end_angle=270,              range_min=0,                range_max=0.9))
        self.setting.append(DetectionSetting(start_angle=280,              end_angle=350,              range_min=0,                range_max=REVERSE_STOP_RANGE))

        self.detected         = [False] * 4
        self.detection_result = [False] * 4

        self.detection_sub     = self.create_subscription(DetectionArray,     self.sub_detection_topic,      self.detection_callback,     self.qos_profile)
        self.path_sub          = self.create_subscription(PathPlanningResult, self.sub_path_topic,           self.path_callback,          self.qos_profile)
        self.traffic_light_sub = self.create_subscription(String,             self.sub_traffic_light_topic,  self.traffic_light_callback, self.qos_profile)
        self.lidar_sub         = self.create_subscription(Bool,               self.sub_lidar_obstacle_topic, self.lidar_callback,         self.qos_profile)
        self.lidar_call_sub    = self.create_subscription(LaserScan,          self.lidar_topic,              self.lidar_call_callback,    self.qos_profile)
        self.parking_line_sub  = self.create_subscription(Float32,            SUB_PARKING_LINE_TOPIC_NAME,   self.parking_line_callback,  self.qos_profile)

        self.publisher = self.create_publisher(MotionCommand, self.pub_topic, self.qos_profile)
        self.timer     = self.create_timer(self.timer_period, self.timer_callback)

        self.detection_checker = [LPFL.StabilityDetector(consec_count=5)] * 4

    # ── 헬퍼 ──────────────────────────────────────────────────────────

    def find_min_distance(self, ranges, angle):
        if ranges[angle] < self.min_distance:
            self.min_distance = ranges[angle]

    def convert_to_parameter(self, value):
        portion    = 1 - (value - MIN_DISTANCE) / (MAX_DISTANCE - MIN_DISTANCE)
        parameter  = MIN_ANGLE_PARAMETER1 + portion * (MAX_ANGLE_PARAMETER1 - MIN_ANGLE_PARAMETER1)
        parameter2 = MIN_ANGLE_PARAMETER2 + portion * (MAX_ANGLE_PARAMETER2 - MIN_ANGLE_PARAMETER2)
        return int(parameter), int(parameter2)

    def distance_keeping_steering(self):
        if self.pl2_x is None or self.slope_age > PL2_TIMEOUT:
            return 0
        error = self.pl2_x - PL2_TARGET_X
        if abs(error) <= PL2_DEADBAND:
            return 0
        steering = error * PL2_GAIN
        steering = max(-7.0, min(7.0, steering))
        return int(round(steering))

    def update_car_count(self):
        """측면 물체의 등장(rising edge)을 카운트"""
        if self.detected[0]:
            self.on_frames  += 1
            self.off_frames  = 0
        else:
            self.off_frames += 1
            self.on_frames   = 0

        if not self.side_object and self.on_frames >= SIDE_ON_FRAMES:
            self.side_object = True
            self.car_count  += 1
            self.get_logger().warn(f">>> {self.car_count}번째 차량 등장!")

        if self.side_object and self.off_frames >= SIDE_OFF_FRAMES:
            self.side_object = False
            self.get_logger().info(f">>> 차량 통과 (현재 카운트: {self.car_count})")

    # ── Callback ──────────────────────────────────────────────────────

    def detection_callback(self, msg: DetectionArray):
        self.detection_data = msg

    def path_callback(self, msg: PathPlanningResult):
        self.path_data = list(zip(msg.x_points, msg.y_points))

    def traffic_light_callback(self, msg: String):
        self.traffic_light_data = msg

    def lidar_callback(self, msg: Bool):
        self.lidar_data = msg

    def lidar_call_callback(self, msg: LaserScan):
        self.lidar_origin_data = msg

    def parking_line_callback(self, msg: Float32):
        self.pl2_x     = msg.data
        self.slope_age = 0

    # ── 메인 제어 루프 ────────────────────────────────────────────────

    def timer_callback(self):
        self.slope_age += 1

        if self.lidar_origin_data is not None:
            ranges = self.lidar_origin_data.ranges

            for i in range(4):
                self.detected[i] = LPFL.detect_object(
                    ranges=ranges,
                    start_angle=self.setting[i].start_angle,
                    end_angle=self.setting[i].end_angle,
                    range_min=self.setting[i].range_min,
                    range_max=self.setting[i].range_max
                )
                self.detection_result[i] = self.detection_checker[i].check_consecutive_detections(self.detected[i])

            match self.state:

                # ── -1: 초기 직진 7초 (180도 무시, 신호등+차1 통과) ──
                case -1:
                    self.steering_command    = self.distance_keeping_steering()
                    self.left_speed_command  = 100
                    self.right_speed_command = 100
                    self.counter += 1
                    if self.counter > IGNORE_TIME:
                        self.state   = 0
                        self.counter = 0
                        self.get_logger().warn(">>> 무시 구간 종료 → 차량 카운트 시작")

                # ── 0: 직진하며 차량 카운트 (2번째 차 등장 시 트리거) ──
                case 0:
                    self.steering_command    = self.distance_keeping_steering()
                    self.left_speed_command  = 70
                    self.right_speed_command = 70

                    self.update_car_count()

                    if self.car_count >= TARGET_CAR_COUNT:
                        self.state   = 90
                        self.counter = 0
                        self.get_logger().warn(f">>> {TARGET_CAR_COUNT}번째 차량 감지! → 0.3초 정차")

                # ── 90: 0.3초 정차 ──
                case 90:
                    self.steering_command    = 0
                    self.left_speed_command  = 0
                    self.right_speed_command = 0
                    self.counter += 1
                    if self.counter >= PAUSE_TIME:
                        self.state   = 91
                        self.counter = 0
                        self.get_logger().warn(">>> 직진 방향 후진 시작")

                # ── 91: 직진 방향 후진 (1초, 파라미터) ──
                case 91:
                    self.steering_command    = 0
                    self.left_speed_command  = -100
                    self.right_speed_command = -100
                    self.counter += 1
                    if self.counter >= STRAIGHT_BACK_TIME:
                        self.state   = 1
                        self.counter = 0
                        self.get_logger().warn(">>> 후진 완료 → 왼쪽 조향 전진")

                # ── 1: 왼쪽 조향 전진 (하드코딩 4.5초) ──
                case 1:
                    self.steering_command    = -7
                    self.left_speed_command  = 100
                    self.right_speed_command = 100
                    self.counter += 1
                    if self.counter >= 45:
                        self.state   = 2
                        self.counter = 0

                # ── 2: 우회전 후진 (하드코딩 6.5초) ──
                case 2:
                    self.checker[1]          = True
                    self.steering_command    = 7
                    self.left_speed_command  = -100
                    self.right_speed_command = -100
                    self.counter += 1
                    if self.counter >= COOLDOWN_TIME:
                        self.state   = 3
                        self.counter = 0

                # ── 3: 직진 후진 ──
                case 3:
                    self.checker[2]          = True
                    self.steering_command    = 0
                    self.left_speed_command  = -30
                    self.right_speed_command = -30
                    self.counter += 1
                    if not self.detected[3] or self.counter > STOP_TIME:
                        self.state   = 4
                        self.counter = 0

                # ── 4: 정차 5초 ──
                case 4:
                    self.steering_command    = 0
                    self.left_speed_command  = 0
                    self.right_speed_command = 0
                    self.counter += 1
                    if self.counter > WAITING_TIME:
                        self.state   = 45
                        self.counter = 0

                # ── 45: 정차 후 직진 2초 ──
                case 45:
                    self.steering_command    = 0
                    self.left_speed_command  = 100
                    self.right_speed_command = 100
                    self.counter += 1
                    if self.counter > FORWARD_AFTER_STOP:
                        self.state   = 5
                        self.counter = 0

                # ── 5: 우회전 출차 (9초) ──
                case 5:
                    self.steering_command    = 7
                    self.left_speed_command  = 100
                    self.right_speed_command = 100
                    self.counter += 1
                    if self.counter > ROTATING_TIME:
                        self.state   = 6
                        self.counter = 0

                # ── 6: 직진 (pl2 거리 유지) ──
                case 6:
                    self.steering_command    = self.distance_keeping_steering()
                    self.left_speed_command  = 100
                    self.right_speed_command = 100

            # 측면 감지 디버그 로그 (state 0에서만)
            if self.state == 0:
                side_dist = ranges[180]
                self.get_logger().info(
                    f"[탐색중] 180도거리={side_dist:.2f}m "
                    f"감지={self.detected[0]} "
                    f"on={self.on_frames} off={self.off_frames} "
                    f"차량수={self.car_count}")

            with open("log.txt", "a") as f:
                f.write(f"state:{self.state}, car_count:{self.car_count}, "
                        f"side_object:{self.side_object}, pl2_x:{self.pl2_x}\n")

            if ranges[self.setting[1].start_angle] < self.min_range:
                self.min_range = ranges[self.setting[1].start_angle]

        pl2_str = f"{self.pl2_x:.0f}" if self.pl2_x is not None else "없음"
        self.get_logger().info(
            f"[state={self.state}] 차량수={self.car_count} pl2_x={pl2_str} "
            f"steering: {self.steering_command}, "
            f"L={self.left_speed_command} R={self.right_speed_command}"
        )

        motion_command_msg             = MotionCommand()
        motion_command_msg.steering    = self.steering_command
        motion_command_msg.left_speed  = self.left_speed_command
        motion_command_msg.right_speed = self.right_speed_command
        self.publisher.publish(motion_command_msg)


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


