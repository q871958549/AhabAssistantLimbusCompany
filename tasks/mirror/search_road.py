import heapq
import re
import time
from enum import Enum
from functools import lru_cache
from time import sleep

import cv2
import numpy as np

from module.automation import auto
from module.config import cfg
from module.logger import log
from module.my_error.my_error import InputAttributeError
from tasks.base.retry import retry
from tasks.mirror.node_entry import enter_node, intercept

# 道路网格参数基于 2560×1440 游戏截图标定。
ROAD_COLUMN_GAP = 520
ROAD_ROW_GAP = 437
# 特征匹配失效时，identify_road 用灰度模板匹配兜底的最低相似度。
ROAD_FALLBACK_THRESHOLD = 0.85
ROAD_TEMPLATE_NAMES = ("up", "mid", "down")


class MirrorMap:
    def __init__(self, floor=1, hard_mode=False):
        self.floor = floor
        self.floor_map = []
        self.map = {}
        self.hard_mode = hard_mode

    def get_next_step(self):
        re_identify = False
        if len(self.floor_map) > 0:
            next_step = self.floor_map.pop(0)
            if next_step is not None:
                return next_step
            else:
                re_identify = True
        else:
            re_identify = True

        if re_identify is True:
            self.floor_map, self.floor_nodes = search_road_from_road_map(hard_mode=self.hard_mode)
            if self.floor_map is True and self.floor_nodes is True:
                # 已通过点击巴士直接进入节点，无路线可缓存；保留 True 会让下次 len() 报错
                self.floor_map, self.floor_nodes = [], []
                return True
            if self.floor_map is False:
                self.floor_map = []
                return False
            if not isinstance(self.floor_map, list):
                self.floor_map = list(self.floor_map)
            self.map[f"floor{self.floor}"] = [self.floor_map[:], self.floor_nodes[:]]

        if len(self.floor_map) > 0:
            next_step = self.floor_map.pop(0)
            return next_step
        else:
            return False

    def enter_next_node(self, next_step):
        if cfg.mirror_keyboard_navigation:
            log.debug(f"通过键盘按键寻路: {next_step}")
            if next_step == "U":
                auto.key_press("up")
            elif next_step == "D":
                auto.key_press("down")
            elif next_step == "M":
                auto.key_press("right")
            sleep(1)
            return _keyboard_enter_succeeded()

        if next_position := self._get_next_position(next_step):
            auto.mouse_click(next_position[0], next_position[1])
            sleep(1.25)
            if enter_node(auto, take_screenshot=True):
                return True
        if auto.click_element("mirror/mybus_default_distance.png", take_screenshot=True):
            sleep(1.25)
            if enter_node(auto, take_screenshot=True):
                return True
        return False

    def _get_next_position(self, direction):
        scale = cfg.set_win_size / 1440
        three_roads = [
            [500 * scale, 50 * scale],
            [500 * scale, 450 * scale],
            [500 * scale, -400 * scale],
        ]
        if direction == "M":
            position = 0
        elif direction == "D":
            position = 1
        elif direction == "U":
            position = 2
        for _ in range(3):
            if bus_position := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
                return [
                    bus_position[0] + three_roads[position][0],
                    bus_position[1] + three_roads[position][1],
                ]
            sleep(1)
        return None

    def refresh_floor(self, floor, reset=False):
        # 卡包页进入新地图时，即使楼层仍未知，也要清空上一层路线。
        if self.floor == floor and not reset:
            return
        log.debug(f"镜牢地图楼层缓存更新: {self.floor} -> {floor}")
        self.floor = floor
        self.floor_map = []


def get_node_weight(x, y):
    scale = cfg.set_win_size / 1440
    road_node_bbox = (
        x - 125 * scale,
        y - 125 * scale,
        x + 125 * scale,
        y + 125 * scale,
    )
    if auto.find_feature_element("mirror/road_in_mir/shop.png", road_node_bbox, 50):
        return 3
    elif auto.find_feature_element("mirror/road_in_mir/event.png", road_node_bbox):
        return 3
    elif auto.find_feature_element(
        "mirror/road_in_mir/battle.png",
        road_node_bbox,
    ):
        return 2
    elif auto.find_feature_element("mirror/road_in_mir/risky_encounter.png", road_node_bbox):
        return 1
    elif auto.find_feature_element("mirror/road_in_mir/focused_encounter.png", road_node_bbox):
        return 0
    return -5


def _keyboard_enter_succeeded() -> bool:
    """检测键盘寻路按键后是否成功进入下一节点。

    成功条件：点击到"进入"按钮。
    """
    if enter_node(auto, take_screenshot=True):
        return True
    return False


# 简单键盘寻路：始终按↑选择第一个节点，完全避免鼠标拖动
def search_road_simple_keyboard():
    """最简单寻路策略：不进行路线规划/相机对齐/节点识别，仅按↑键选择第一个节点。

    适用于 Steam 环境下鼠标拖动地图导致卡死的场景，依赖 mirror_keyboard_navigation。
    """
    if not cfg.mirror_keyboard_navigation:
        log.warning("简单键盘寻路需要启用键盘寻路模式")
        return False

    auto.mouse_to_blank()
    sleep(0.3)

    for attempt in range(2):
        log.debug(f"简单键盘寻路: 第 {attempt + 1} 次尝试按↑")
        auto.key_press("up")
        sleep(1)

        if _keyboard_enter_succeeded():
            return True

    log.debug("简单键盘寻路失败，需回退到常规寻路")
    return False


def _pan_bus_into_safe_zone(
    bus_position,
    target_x: float,
    target_y: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    scale: float,
    start_time: float,
    max_drags: int = 3,
):
    """Damped, bounded map pan inside the safe viewport with border-stall and lost-bus recovery."""
    from tasks.base.retry import check_times

    if bus_position is None:
        return None
    if x_bounds[0] <= bus_position[0] <= x_bounds[1] and y_bounds[0] <= bus_position[1] <= y_bounds[1]:
        return bus_position

    min_x, max_x = 360 * scale, 2200 * scale
    min_y, max_y = 280 * scale, 1100 * scale

    for _ in range(max_drags):
        if auto.get_restore_time() is not None:
            start_time = max(start_time, auto.get_restore_time())
        if check_times(start_time, logs=False):
            from tasks.base.back_init_menu import back_init_menu

            back_init_menu()
            return None

        step_dx = max(-420 * scale, min(420 * scale, (target_x - bus_position[0]) * 0.65))
        step_dy = max(-360 * scale, min(360 * scale, (target_y - bus_position[1]) * 0.65))
        if abs(step_dx) < 20 * scale and abs(step_dy) < 20 * scale:
            return bus_position

        sx_low, sx_high = max(min_x, min_x - step_dx), min(max_x, max_x - step_dx)
        sy_low, sy_high = max(min_y, min_y - step_dy), min(max_y, max_y - step_dy)
        sx = max(sx_low, min(sx_high, 1280 * scale - step_dx * 0.5))
        sy = max(sy_low, min(sy_high, 700 * scale - step_dy * 0.5))

        auto.mouse_drag(sx, sy, drag_time=0.6, dx=step_dx, dy=step_dy)
        sleep(0.45)
        auto.mouse_to_blank()

        new_bus = auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True)
        if new_bus is None:
            auto.mouse_drag(
                1280 * scale,
                700 * scale,
                drag_time=0.5,
                dx=-step_dx * 0.6,
                dy=-step_dy * 0.6,
            )
            sleep(0.45)
            auto.mouse_to_blank()
            return auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True)

        if abs(new_bus[0] - bus_position[0]) < 25 * scale and abs(new_bus[1] - bus_position[1]) < 25 * scale:
            return new_bus

        bus_position = new_bus
        if x_bounds[0] <= bus_position[0] <= x_bounds[1] and y_bounds[0] <= bus_position[1] <= y_bounds[1]:
            return bus_position

    return bus_position


def _recover_bus_to_viewport(scale: float) -> tuple[str, list | tuple | None]:
    """Recover map camera when the Bus icon has been dragged off-screen."""
    if cfg.mirror_keyboard_navigation:
        auto.key_press("left")
        sleep(0.6)
        if bus_pos := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
            return "bus", bus_pos

        for key in ("right", "up", "down"):
            auto.key_press(key)
            sleep(0.7)
            if enter_node(auto, take_screenshot=True):
                return "entered", None
            if bus_pos := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
                return "bus", bus_pos

    for pull_dx in (420 * scale, -420 * scale):
        auto.mouse_drag(1280 * scale, 700 * scale, drag_time=0.5, dx=pull_dx, dy=0)
        sleep(0.45)
        auto.mouse_to_blank()
        if bus_pos := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
            return "bus", bus_pos

    return "lost", None


# 在默认缩放情况下，进行镜牢寻路
def search_road_default_distance():
    start_time = time.time()
    scale = cfg.set_win_size / 1440
    three_roads = [
        [500 * scale, 50 * scale],
        [500 * scale, 450 * scale],
        [500 * scale, -400 * scale],
    ]

    auto.mouse_to_blank()
    while auto.take_screenshot() is None:
        continue
    if retry() is False:
        return False
    # 判断中、下两个节点是否有权重3的节点，有的话直接选择进入
    node_weight = {}
    if bus_position := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
        for road in three_roads[:2]:
            node_x = bus_position[0] + road[0]
            node_y = bus_position[1] + road[1]
            weight = get_node_weight(node_x, node_y)
            node_weight[(node_x, node_y)] = weight
        max_weight = max(node_weight.values())
        if max_weight == 3:
            road_list = sorted(node_weight, key=node_weight.get, reverse=True)
            road = road_list[0]
            if 0 < road[0] < cfg.set_win_size * 16 / 9 and 0 < road[1] < cfg.set_win_size:
                auto.mouse_click(road[0], road[1])
                sleep(0.75)
                if enter_node(auto, take_screenshot=True):
                    return True
    # 如果中、下两个节点没有权重3的节点，查看所有节点的权重，选择权重最大的节点进入
    if bus_position := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
        _pan_bus_into_safe_zone(
            bus_position,
            target_x=bus_position[0],
            target_y=650 * scale,
            x_bounds=(0, 2560 * scale),
            y_bounds=(540 * scale, 760 * scale),
            scale=scale,
            start_time=start_time,
            max_drags=3,
        )

    node_list = []
    if bus_position := auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True):
        for road in three_roads[:2]:
            node_x = bus_position[0] + road[0]
            node_y = bus_position[1] + road[1]
            node_list.append((node_x, node_y))
        old_weight = node_weight.values()
        all_node_weight = dict(zip(node_list, old_weight))
        for road in three_roads[2:]:
            node_x = bus_position[0] + road[0]
            node_y = bus_position[1] + road[1]
            weight = get_node_weight(node_x, node_y)
            all_node_weight[(node_x, node_y)] = weight
        all_node_weight[bus_position[0], bus_position[1]] = -6
        # 根据all_node_weight，按照各个键的值，从大到小以生成只有键的新的列表
        road_list = sorted(all_node_weight, key=all_node_weight.get, reverse=True)
        for road in road_list:
            if 0 < road[0] < cfg.set_win_size * 16 / 9 and 0 < road[1] < cfg.set_win_size:
                auto.mouse_click(road[0], road[1])
                sleep(0.75)
                if enter_node(auto, take_screenshot=True):
                    return True
    return False


# 如果默认缩放无法镜牢寻路，进行滚轮缩放后继续寻路
def search_road_farthest_distance():
    scale = cfg.set_win_size / 1440
    auto.mouse_click_blank()
    if not auto.mouse_scroll():
        raise InputAttributeError("后台输入不支持滚轮操作!")
    while auto.take_screenshot() is None:
        continue
    if retry() is False:
        return False
    three_roads = [
        [250 * scale, -200 * scale],
        [250 * scale, 0],
        [250 * scale, 225 * scale],
    ]
    if bus_position := auto.find_element("mirror/mybus_maximum_distance.png"):
        for road in three_roads:
            road[0] += bus_position[0]
            road[1] += bus_position[1]
            if 0 < road[0] < cfg.set_win_size * 16 / 9 and 0 < road[1] < cfg.set_win_size:
                auto.mouse_click(road[0], road[1])
                sleep(0.75)
                if enter_node(auto, take_screenshot=True):
                    return True
        auto.mouse_click(bus_position[0], bus_position[1])
        if enter_node(auto, take_screenshot=True):
            return True
    return False


def search_road_from_road_map(hard_mode=False):
    start_time = time.time()
    scale = cfg.set_win_size / 1440

    if auto.click_element("mirror/mybus_default_distance.png", take_screenshot=True):
        sleep(0.75)
        if enter_node(auto, take_screenshot=True):
            return True, True

    bus_pos = auto.find_element("mirror/mybus_default_distance.png", take_screenshot=True)
    if bus_pos is None:
        status, bus_pos = _recover_bus_to_viewport(scale)
        if status == "entered":
            return True, True
        if bus_pos is None:
            log.warning("未能找回地图巴士坐标，跳过本轮拖屏寻路")
            return [], []

    max_bus_x = 1300 * scale if hard_mode else 900 * scale
    bus_pos = _pan_bus_into_safe_zone(
        bus_pos,
        target_x=420 * scale,
        target_y=690 * scale,
        x_bounds=(180 * scale, max_bus_x),
        y_bounds=(280 * scale, 1120 * scale),
        scale=scale,
        start_time=start_time,
        max_drags=3,
    )
    if bus_pos is None:
        return [], []

    all_nodes = identify_nodes(bus_pos[0])
    if not all_nodes:  # identify_nodes() 可能返回 None（如只剩得分低于阈值的 Boss 节点）
        log.warning("未识别到地图节点，无法规划路线")
        return [], []
    y_area = divide_the_area_by_y(all_nodes)
    reset_position = False
    bus_row = Row.MID
    if len(y_area) == 2:
        if bus_pos[1] > y_area[0][0][1][1] + 50 * scale:
            reset_position = "Bottom"
            bus_row = Row.BOTTOM
        else:
            reset_position = "Top"
            bus_row = Row.TOP
    elif len(y_area) == 1:
        nodes_column = divide_the_area_by_x(all_nodes)
        connections = identify_road(bus_pos, nodes_column[:1], bus_row)
        # 没有 Bus 到首列的连线时，无法推导下一步方向。
        if not connections:
            return [], []

        _, source_position, target_position = connections[0]
        row_delta = target_position.value - source_position.value
        return [{1: "U", 0: "M", -1: "D"}[row_delta]], ["unknown"]
    if reset_position is not False:
        set_y_position = 920 * scale if reset_position == "Bottom" else 420 * scale
        bus_pos = _pan_bus_into_safe_zone(
            bus_pos,
            target_x=520 * scale,
            target_y=set_y_position,
            x_bounds=(260 * scale, 1150 * scale),
            y_bounds=(set_y_position - 90 * scale, set_y_position + 90 * scale),
            scale=scale,
            start_time=start_time,
            max_drags=2,
        )
        if bus_pos is None:
            return [], []
        all_nodes = identify_nodes(bus_pos[0])
        if not all_nodes:  # identify_nodes() 可能返回 None，无法继续按列分组。
            log.warning("调整地图位置后未识别到节点")
            return [], []

    nodes_column = divide_the_area_by_x(all_nodes)
    connections = identify_road(bus_pos, nodes_column, bus_row)

    route_graph = RouteGraph(
        nodes_column,
        bus_row=bus_row,
        bus_position=bus_pos,
        hard_mode=hard_mode,
    )
    route_graph.init_road(connections)

    min_weight, path = route_graph.find_min_weight_route()

    if path:
        # 生成方向列表
        directions, road_class_list = route_graph.get_path_directions(path)
        log.debug(f"最小权重: {min_weight}")
        log.debug(f"路径方向: {directions}")
        log.debug(f"行走路径: {road_class_list}")
        return directions, road_class_list
    else:
        log.warning("未能检测到有效路径")

    return [], []


# battle 是常规遭遇战，boss_battle 是 Boss 战，event 是事件，focused_encounter 是集中遭遇战（链式战）
# risky_encounter 是精锐遭遇战（链式战），shop 是商店，abnormality_focused_encounter 是异想体集中遭遇战

@lru_cache(maxsize=1)
def _get_ort_session():
    """缓存 ONNX 推理会话，模型全进程只加载一次。"""
    import onnxruntime as ort

    return ort.InferenceSession("./assets/model/best.onnx")


def identify_nodes(bus_x, *, frame=None):
    import numpy as np

    model_input_height = 544
    model_input_width = 960
    confidence_threshold = 0.4
    classes = [
        "battle",
        "boss_battle",
        "event",
        "focused_encounter",
        "risky_encounter",
        "shop",
        "abnormality_focused_encounter",
    ]
    if frame is None:
        if auto.take_screenshot(gray=False) is None:
            return None
        frame = auto.screenshot
    original = np.array(frame)
    session = _get_ort_session()

    # 等比例缩放并填充到模型输入尺寸；保留比例和偏移以便还原检测框坐标。
    height, width = original.shape[:2]
    image_scale = min(model_input_width / width, model_input_height / height)
    resized_width = round(width * image_scale)
    resized_height = round(height * image_scale)
    resized = cv2.resize(original[:, :, :3], (resized_width, resized_height))
    pad_x = (model_input_width - resized_width) // 2
    pad_y = (model_input_height - resized_height) // 2
    model_input = np.full((model_input_height, model_input_width, 3), 114, np.uint8)
    model_input[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    blob = cv2.dnn.blobFromImage(
        model_input,
        scalefactor=1 / 255,
        size=(model_input_width, model_input_height),
        swapRB=False,
    )

    outputs = session.run(None, {session.get_inputs()[0].name: blob})[0]
    outputs = cv2.transpose(outputs[0])
    boxes = []
    scores = []
    class_ids = []
    # 收集超过置信度阈值的候选框，供 NMS 去除重叠检测。
    for output in outputs:
        # 一维数组用 argmax 取类别；OpenCV 5 的 minMaxLoc 对一维数组返回的位置轴不同，会使类别恒为 0
        class_id = int(np.argmax(output[4:]))
        max_score = float(output[4 + class_id])
        if max_score < confidence_threshold:
            continue
        boxes.append([output[0] - output[2] / 2, output[1] - output[3] / 2, output[2], output[3]])
        scores.append(float(max_score))
        class_ids.append(class_id)

    result_boxes = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        confidence_threshold,
        0.4,
        0.5,
    )
    if len(result_boxes) == 0:
        return None

    node_list = []
    # 将 NMS 保留框还原到截图坐标，并过滤 Bus 所在列、左侧及纵向越界的节点。
    for result_index in result_boxes:
        index = int(np.asarray(result_index).reshape(-1)[0])
        x, y, box_width, box_height = (float(value) for value in boxes[index])
        center = (
            int((x + box_width / 2 - pad_x) / image_scale),
            int((y + box_height / 2 - pad_y) / image_scale),
        )
        if center[0] >= bus_x + ROAD_COLUMN_GAP * cfg.set_win_size / 1440 / 2 and 0 <= center[1] < height:
            node_list.append([classes[class_ids[index]], center])
    return node_list


def identify_road(bus_position, nodes_column, bus_row, *, reuse_frame=False):
    """返回相邻节点列中经模板确认的连接。"""
    if not nodes_column or (not reuse_frame and auto.take_screenshot() is None):
        return []

    scale = cfg.set_win_size / 1440
    source_columns = [[["bus", bus_position]], *nodes_column[:-1]]
    connections = []

    # 逐对检查相邻列节点，并用方向模板确认实际存在的道路。
    for column_number, (source_nodes, target_nodes) in enumerate(
        zip(source_columns, nodes_column),
        start=1,
    ):
        for source in source_nodes:
            source_position = (
                bus_row
                if column_number == 1
                else _position_from_y(source[1][1], bus_position, bus_row)
            )

            for target in target_nodes:
                x_gap = target[1][0] - source[1][0]
                if abs(x_gap - ROAD_COLUMN_GAP * scale) > ROAD_COLUMN_GAP * scale / 4:
                    continue
                target_position = _position_from_y(target[1][1], bus_position, bus_row)
                if source_position is None or target_position is None:
                    continue

                row_delta = target_position.value - source_position.value
                template = {1: "up", 0: "mid", -1: "down"}.get(row_delta)
                if template is None:
                    continue

                midpoint = (
                    (source[1][0] + target[1][0]) / 2,
                    (source[1][1] + target[1][1]) / 2,
                )

                crop = (
                    midpoint[0] - ROAD_COLUMN_GAP * scale / 2,
                    midpoint[1] - ROAD_ROW_GAP * scale / 2,
                    midpoint[0] + ROAD_COLUMN_GAP * scale / 2,
                    midpoint[1] + ROAD_ROW_GAP * scale / 2,
                )

                if auto.find_element(
                    f"mirror/road_in_mir/{template}.png",
                    my_crop=crop,
                    model="aggressive",
                ):
                    connections.append((column_number, source_position, target_position))
                    continue

                # aggressive 匹配失效（如 FLANN 非连续数组报错被吞）时，
                # 在同一裁剪区域用灰度 matchTemplate 兜底确认连线。
                frame = getattr(auto, "screenshot", None)
                if frame is not None:
                    score = _road_template_grayscale_score(frame, crop, template)
                    if score >= ROAD_FALLBACK_THRESHOLD:
                        connections.append((column_number, source_position, target_position))

    return connections


def _position_from_y(y, bus_position, bus_row):
    """把屏幕 Y 坐标映射到相对 Bus 的逻辑行。"""
    y_gap = ROAD_ROW_GAP * cfg.set_win_size / 1440
    position_value = bus_row.value + round((bus_position[1] - y) / y_gap)

    try:
        return Row(position_value)
    except ValueError:
        return None


def _road_template_grayscale_score(frame, crop, template_name):
    """在同一裁剪区域用灰度 matchTemplate 计算道路模板相似度（兜底路径）。

    返回最高相似度（0~1）；帧或模板不可用时返回 -1。只接受 up/mid/down 模板。
    """
    if template_name not in ROAD_TEMPLATE_NAMES:
        return -1.0
    # 延迟导入：模块顶层不引入 utils.image_utils，保持 import 链轻量。
    try:
        from utils.image_utils import ImageUtils

        template = ImageUtils.load_image(f"mirror/road_in_mir/{template_name}.png")
    except Exception as exc:  # 模板缺失或依赖不可用时直接放弃兜底。
        log.debug(f"道路兜底模板不可用：{exc}")
        return -1.0
    if template is None:
        return -1.0
    try:
        # 帧可能是 PIL Image 或 ndarray，统一转为 ndarray。
        if hasattr(frame, "convert"):
            frame = np.array(frame)
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        x1, y1, x2, y2 = (int(round(v)) for v in crop)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        region = frame[y1:y2, x1:x2]
        if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
            return -1.0
        result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return float(max_val)
    except Exception as exc:
        log.debug(f"道路兜底匹配失败：{exc}")
        return -1.0


def divide_the_area_by_y(data):
    # 步骤1：按y坐标从小到大排序（确保相近的y相邻）
    sorted_by_y = sorted(data, key=lambda item: item[1][1])  # item[1]是坐标元组，item[1][1]是y值

    # 步骤2：分组（y相近的归为一组，阈值可根据需求调整）
    tolerance = ROAD_ROW_GAP * cfg.set_win_size / 1440 / 4
    groups = []
    for item in sorted_by_y:
        current_y = item[1][1]
        if not groups:
            # 第一个元素，新建组
            groups.append([item])
        else:
            # 检查当前元素与最后一个组的最后一个元素的y差值
            last_group_last_y = groups[-1][-1][1][1]
            if current_y - last_group_last_y <= tolerance:
                # 加入最后一个组
                groups[-1].append(item)
            else:
                # 新建组
                groups.append([item])
    return groups


def divide_the_area_by_x(data):
    # 步骤1：按x坐标从小到大排序（确保相近的x相邻）
    sorted_by_x = sorted(data, key=lambda item: item[1][0])

    # 步骤2：分组（x相近的归为一组，阈值可根据需求调整）
    tolerance = ROAD_COLUMN_GAP * cfg.set_win_size / 1440 / 4
    groups = []
    for item in sorted_by_x:
        current_x = item[1][0]
        if not groups:
            # 第一个元素，新建组
            groups.append([item])
        else:
            # 检查当前元素与最后一个组的最后一个元素的x差值
            last_group_last_x = groups[-1][-1][1][0]
            if current_x - last_group_last_x <= tolerance:
                # 加入最后一个组
                groups[-1].append(item)
            else:
                # 新建组
                groups.append([item])

    # 步骤3：每个组内按y坐标从小到大排序
    for group in groups:
        group.sort(key=lambda item: item[1][1])

    log.debug(f"识别到的节点/线段分组后：{groups}")

    return groups


all_node_weight = {
    "battle": 4,
    "boss_battle": 6,
    "event": 1,
    "focused_encounter": 6,
    "risky_encounter": 7,
    "shop": 2,
    "abnormality_focused_encounter": 6,
}

DEFAULT_WEIGHT = 999  # 默认不可达权重


class Row(Enum):
    TOP = 1
    MID = 0
    BOTTOM = -1


_ROUTE_KINDS = {
    "battle": "normal_battle",
    "boss_battle": "boss",
    "event": "abnormality_event",
    "shop": "shop",
    "risky_encounter": "risky_battle",
    "focused_encounter": "focused_battle",
    "abnormality_focused_encounter": "focused_battle",
}


def _keyboard_options(bus, columns, links):
    """Keep only observed edges from this bus. Never promote a future node to a first move."""
    seen = {}
    for depth, column in enumerate(columns, 1):
        for kind, point in column:
            row = _position_from_y(point[1], bus, Row.MID)
            if row is None or kind not in _ROUTE_KINDS:
                continue
            if (depth, row) in seen:
                return [], {}
            seen[depth, row] = {
                "id": f"{depth}-{row.name}", "kind": _ROUTE_KINDS[kind],
                "is_reachable": False, "next_ids": [], "label": kind,
            }
    moves = {}
    for depth, src, dst in sorted(links, key=lambda link: link[0]):
        node = seen.get((depth, dst))
        if node is None:
            continue
        if depth == 1 and src == Row.MID:
            node["is_reachable"] = True
            moves[node["id"]] = {Row.TOP: "U", Row.MID: "M", Row.BOTTOM: "D"}[dst]
        elif depth == 2 and (parent := seen.get((1, src))) and parent["is_reachable"]:
            parent["next_ids"].append(node["id"])
    children = {child for item in seen.values() for child in item["next_ids"]}
    nodes = [n for n in seen.values() if n["is_reachable"] or n["id"] in children]
    return nodes, moves


def route_dialog_visible() -> bool:
    return any(auto.find_element(f"mirror/{asset}.png", model="clam", threshold=.85)
               for asset in ("road_in_mir/towindow&forfeit_confirm_assets", "claim_reward/claim_rewards_confirm_assets"))


def _straight_shop() -> tuple[int, int, int, int] | None:
    """Require an unobscured map, one detected shop and a real edge from this bus."""
    frame = auto.take_screenshot(gray=False)
    if frame is None or frame.height != cfg.set_win_size or abs(frame.width / frame.height - 16 / 9) > .02:
        return None
    auto.screenshot = frame.convert("L")
    scale = frame.height / 1440
    # The F1 stall has a lit currency header (peak 228). A pause veil halves it.
    header = tuple(round(v * scale) for v in (1940, 39, 2290, 119))
    if (auto.screenshot.crop(header).getextrema()[1] < 175 or route_dialog_visible()
            or not auto.find_element("mirror/road_in_mir/legend_assets.png", model="clam", threshold=.85)
            or auto.find_element("mirror/road_in_mir/enter_assets.png", model="clam")):
        return None
    bus = auto.find_element("mirror/mybus_default_distance.png", model="clam", threshold=.85)
    if not bus:
        return None
    nodes = identify_nodes(bus[0], frame=frame)
    if not nodes or len(nodes) != 1 or nodes[0][0] != "shop":
        return None
    x, y = nodes[0][1]
    if (abs((x - bus[0]) / scale - ROAD_COLUMN_GAP) > 45 or abs(y - bus[1]) > 75 * scale
            or not 540 < x / scale < 2070 or not 270 < y / scale < 1100
            or identify_road(bus, [nodes], Row.MID, reuse_frame=True) != [(1, Row.MID, Row.MID)]):
        return None
    return bus[0], bus[1], x, y


def retry_straight_shop(routes: list[dict], owner=None) -> bool:
    """One pointer retry inside the existing recovery budget. True means Enter sent, not arrival."""
    if len(routes) < 2 or not all(
        r.get("direction") == "M" and r.get("available") == {"M": "shop"}
        and r.get("path") == ["shop"] and r.get("enter_clicked") is False for r in routes[-2:]
    ):
        return False
    first = _straight_shop()
    if not first:
        return False
    auto.sleep(.25)
    second = _straight_shop()
    scale = cfg.set_win_size / 1440
    if not second or not np.allclose(first, second, atol=8 * scale, rtol=0):
        return False
    if not auto.mouse_click(second[2], second[3]):
        return False
    auto.sleep(1)
    if auto.take_screenshot() is None or route_dialog_visible():
        return False
    # Enter icon centered at (2200, 1084) in the 2560×1440 template.
    button = auto.find_element("mirror/road_in_mir/enter_assets.png", model="clam", threshold=.90)
    if not button or not np.allclose(button, (2200 * scale, 1084 * scale), atol=30 * scale, rtol=0):
        return False
    if owner is not None and owner.floor >= 11 and intercept(owner, auto, present=True):
        return False
    return bool(auto.mouse_click(*button))


def _map_cost(digits):
    if not isinstance(digits, (list, tuple)) or len(digits) != 1:
        return None
    raw = str(digits[0]).strip()
    if re.fullmatch(r"(?:[0-9]{1,5}|[0-9]{1,2},[0-9]{3})", raw):
        return int(raw.replace(",", ""))
    return None


def record_settled_funds(advisor, floor: int, shot, alive: int | None) -> None:
    """Only called on the settled map using its existing automation frame."""
    ledger = getattr(advisor, "decision_ledger", None)
    routes = getattr(ledger, "floors", {}).get(floor, {}).get("routes") or []
    if not routes or routes[-1].get("path") != ["boss"] or routes[-1].get("enter_clicked") is not True:
        return
    result = _battle_resources(advisor, floor, shot, "boss")
    if "pack_funds" in result:
        ledger.record(floor, "boss_balance", balance=result["pack_funds"], alive=alive)


def _battle_resources(advisor, floor, frame, kind):
    if (kind == "boss" and type(floor) is int and 5 <= floor <= 9 and getattr(advisor, "hard_mode", False)
            and getattr(advisor, "archetype", None) == "charge"
            and getattr(advisor, "secondary_archetype", None) == "tremor"
            and getattr(frame, "size", None) == (2560, 1440)):
        # Both boxes read the cost field on this map, never the adjacent star count.
        try:
            wide = _map_cost(auto.find_text_element("", my_crop=(2185, 45, 2310, 135), only_text=True))
            tight = _map_cost(auto.find_text_element("", my_crop=(2198, 56, 2306, 128), only_text=True))
            if wide is not None and wide == tight:
                return {"pack_funds": wide}
        except (TypeError, ValueError, RuntimeError) as exc:
            log.debug(f"未核实末次地图经费，保留原选包策略 {exc}")
        return {}
    if not getattr(advisor, "hollow_farm", False):
        return {}
    from tasks.mirror.hollow_farm import read_map_sins

    if kind == "boss" and floor in (4, 5):
        return {"map_sins": read_map_sins(frame)}
    if type(floor) is int and 1 <= floor <= 5:
        gifts = getattr(advisor, "owned_gifts", None)
        if kind == "normal_battle" and isinstance(gifts, list) and all(isinstance(g, str) for g in gifts):
            return {"map_sins": read_map_sins(frame),
                    "grand_welcome_seen": any("盛情款待" in g for g in gifts)}
        # Capture the following balance even if the next stop is an event or shop.
        row = getattr(advisor.decision_ledger, "floors", {}).get(floor, {})
        routes = row.get("routes", [])
        if routes and "grand_welcome_seen" in routes[-1] and routes[-1].get("enter_clicked") is True:
            return {"map_sins": read_map_sins(frame)}
    return {}


def plan_keyboard_step(advisor, floor, *, map_alive=None):
    """Read the unpanned map once. Keep the original keyboard fallback for an unreadable map."""
    if not (cfg.mirror_keyboard_navigation and advisor and advisor.is_enabled):
        return None
    frame = auto.take_screenshot(gray=False)
    if frame is None:
        return None
    # All templates, OCR, and the detector must refer to the same viewport.
    auto.screenshot = frame.convert("L")
    bus = auto.find_element("mirror/mybus_default_distance.png")
    if not bus:
        return None
    raw = identify_nodes(bus[0], frame=frame)
    if not raw:
        return None
    columns = divide_the_area_by_x(raw)[:2]
    links = identify_road(bus, columns, Row.MID, reuse_frame=True)
    nodes, moves = _keyboard_options(bus, columns, links)
    if not moves:
        return None
    # A single confirmed edge leaves no route decision. Skip shop OCR and path scoring.
    ledger = getattr(advisor, "decision_ledger", None)
    if len(moves) == 1:
        node_id, direction = next(iter(moves.items()))
        if ledger is not None:
            kind = next(n["kind"] for n in nodes if n["id"] == node_id)
            ledger.record(floor, "route", direction=direction, available={direction: kind}, path=[kind],
                          map_alive=map_alive, **_battle_resources(advisor, floor, frame, kind))
        return direction
    # Cost is the rightmost field. Never use the adjacent starlight or a previous shop balance.
    cost = None
    confirmed_alive = None
    if any(n["kind"] == "shop" for n in nodes):
        roi = tuple(round(v * cfg.set_win_size / 1440) for v in (2185, 45, 2310, 135))
        try:
            cost = _map_cost(auto.find_text_element("", my_crop=roi, only_text=True))
        except Exception as exc:
            log.debug(f"路线经费不可读，保留连线评分: {exc}")
        if map_alive is not None and 1 <= map_alive <= 12 and frame.mode == "RGB":
            from module.expert.self_audit import count_alive_sinners_from_bar

            if count_alive_sinners_from_bar(frame) == map_alive:
                confirmed_alive = map_alive
    # The keyboard view does not report a verified party average. Do not
    # assume full health and claim the healthy-party bonus for risky nodes.
    choice = advisor.choose_next_node(
        floor=floor, nodes=nodes, avg_hp_pct=0.70, cost=cost or 0, screenshot=frame, confirmed_alive=confirmed_alive,
    )
    if not isinstance(choice, dict):
        return None
    direction = moves.get(choice.get("recommended_node_id"))
    if direction and ledger is not None:
        labels = {n["id"]: n["kind"] for n in nodes}
        ledger.record(
            floor, "route", direction=direction, available={d: labels[k] for k, d in moves.items()},
            path=[labels.get(n, "unknown") for n in choice.get("best_path", [])[:2]],
            map_alive=map_alive, confirmed_alive=confirmed_alive, cost=cost,
            **_battle_resources(advisor, floor, frame, labels[choice["recommended_node_id"]]),
        )
    return direction


class Node:
    def __init__(self, node_class: str = None, weight: float = DEFAULT_WEIGHT):
        self.node_class = node_class  # 节点标识
        self.weight = weight  # 节点权重
        self.next_nodes = []  # 指向的下一列节点列表（Node对象）

    def add_next_node(self, next_node) -> None:
        """添加下一列节点（自动去重）"""
        if next_node not in self.next_nodes:
            self.next_nodes.append(next_node)

    def __repr__(self):
        return f"Node({self.node_class}, 权重={self.weight}, 指向={self.next_nodes})"


class RouteGraph:
    def __init__(
        self,
        all_nodes: list,
        bus_row,
        bus_position,
        hard_mode=False,
    ):
        """初始化三行路线图；连线由 init_road() 写入。"""
        self.bus_row = bus_row
        self.column_count = 0  # 当前已创建的路线图列数，包含 Bus 起始列及自动补齐的商店/Boss 列。
        self.columns = {}
        self._add_new_column()
        self._set_node(1, bus_row, "bus", 1)
        self.hard_mode = hard_mode
        self._init_node(all_nodes, bus_position)

    def _add_new_column(self):
        self.columns[f"column{self.column_count + 1}"] = {
            Row.TOP: Node(),
            Row.MID: Node(),
            Row.BOTTOM: Node(),
        }
        self.column_count += 1

    def _set_node(self, column_number, position, class_name, weight):
        this_column = self.columns[f"column{column_number}"]
        this_column[position].node_class = class_name
        this_column[position].weight = weight

    def _init_node(self, all_nodes, bus_position):
        for column_data in all_nodes:
            self._add_new_column()
            for node_entry in column_data:
                vertical_pos = _position_from_y(node_entry[1][1], bus_position, self.bus_row)
                if vertical_pos is None:
                    continue
                self._set_node(
                    self.column_count,
                    vertical_pos,
                    node_entry[0],
                    all_node_weight[node_entry[0]],
                )

        if self.hard_mode is False:
            exit_flag = False
            for j in [Row.TOP, Row.MID, Row.BOTTOM]:
                if self.columns[f"column{self.column_count}"][j].node_class in [
                    "shop",
                    "boss_battle",
                ]:
                    exit_flag = True
                    break
            if exit_flag is False:
                self._add_new_column()
                self._set_node(self.column_count, Row.MID, "shop", 1)
                for j in [Row.TOP, Row.MID, Row.BOTTOM]:
                    self.columns[f"column{self.column_count - 1}"][j].add_next_node(
                        self.columns[f"column{self.column_count}"][Row.MID]
                    )

            exit_flag = False
            for j in [Row.TOP, Row.MID, Row.BOTTOM]:
                if self.columns[f"column{self.column_count}"][j].node_class in ["boss_battle"]:
                    exit_flag = True
                    break
            if exit_flag is False:
                self._add_new_column()
                self._set_node(self.column_count, Row.MID, "boss_battle", 1)
                for j in [Row.TOP, Row.MID, Row.BOTTOM]:
                    self.columns[f"column{self.column_count - 1}"][j].add_next_node(
                        self.columns[f"column{self.column_count}"][Row.MID]
                    )

    def init_road(self, connections):
        """写入图片匹配确认的连线。"""
        for column_number, source_position, target_position in connections:
            if self.hard_mode and column_number > 2:
                continue
            source = self.columns[f"column{column_number}"][source_position]
            target = self.columns[f"column{column_number + 1}"][target_position]
            source.add_next_node(target)

    def get_node_column_info(self, node: Node) -> tuple:
        """辅助方法：获取节点所在的列号、列内位置"""
        for column_key, column_nodes in self.columns.items():
            for pos, n in column_nodes.items():
                if n == node:
                    column_number = int(column_key.replace("column", ""))
                    return column_key, column_number, pos
        return None, None, None

    def find_min_weight_route(self) -> tuple[float, list[Node]]:
        """
        使用Dijkstra算法计算从入口到出口的最小权重路径
        返回：(最小总权重, 路径节点列表)
        """
        # 确定起点节点（column1 的初始公交位置）
        start_node = self.columns["column1"][self.bus_row]

        # 收集所有终点节点（boss_battle）
        end_nodes = []
        for column in self.columns.values():
            for pos_node in column.values():
                if pos_node.node_class in ["boss_battle"]:
                    end_nodes.append(pos_node)

        if not end_nodes:
            # 确定目标列：至多三列，取当前最大列（不超过 3）
            current_max_column = self.column_count
            target_column_number = min(current_max_column, 3)
            target_column = f"column{target_column_number}"

            # 检查目标列是否存在
            if target_column not in self.columns:
                return float("inf"), []  # 目标列不存在，无法到达

            # 收集目标列的所有节点
            target_nodes = list(self.columns[target_column].values())
            if not target_nodes:
                return float("inf"), []  # 目标列无节点，无法到达

            # 初始化距离字典，所有节点初始距离为无穷大，起点距离为自身权重
            distances = {
                node: float("inf")
                for column in self.columns.values()
                for pos_node in column.values()
                for node in [pos_node]
            }
            distances[start_node] = start_node.weight

            # 优先队列：(当前总权重, 节点唯一标识（避免比较Node）, 当前节点, 路径列表)
            heap = []
            heapq.heappush(heap, (start_node.weight, id(start_node), start_node, [start_node]))

            # 记录已处理的节点
            processed = set()

            min_total = float("inf")
            min_path = []

            while heap:
                current_total, _, current_node, current_path = heapq.heappop(heap)

                if current_node in processed:
                    continue
                processed.add(current_node)

                # 检查是否是目标节点（目标列的节点）
                if current_node in target_nodes:
                    # 更新最小路径
                    if current_total < min_total:
                        min_total = current_total
                        min_path = current_path.copy()

                # 遍历所有邻接节点
                for next_node in current_node.next_nodes:
                    if next_node in processed:
                        continue  # 已处理过，跳过

                    new_total = current_total + next_node.weight
                    new_path = current_path + [next_node]

                    # 如果找到更短路径，更新距离并加入队列
                    if new_total < distances[next_node]:
                        distances[next_node] = new_total
                        heapq.heappush(heap, (new_total, id(next_node), next_node, new_path))

            # 返回找到的最小路径，若没有则返回无穷大和空列表
            return (min_total, min_path) if min_total != float("inf") else (float("inf"), [])

        # 初始化距离字典，所有节点初始距离为无穷大，起点距离为自身权重
        distances = {
            node: float("inf")
            for column in self.columns.values()
            for pos_node in column.values()
            for node in [pos_node]
        }
        distances[start_node] = start_node.weight

        # 优先队列：(当前总权重, 节点唯一标识（避免比较Node）, 当前节点, 路径列表)
        heap = []
        heapq.heappush(heap, (start_node.weight, id(start_node), start_node, [start_node]))

        # 记录已处理的节点（优化：当节点第一次弹出时，已找到最短路径）
        processed = set()

        while heap:
            current_total, _, current_node, current_path = heapq.heappop(heap)  # 忽略辅助标识

            if current_node in processed:
                continue
            processed.add(current_node)

            # 到达终点，返回结果
            if current_node in end_nodes:
                return current_total, current_path

            # 遍历所有邻接节点
            for next_node in current_node.next_nodes:
                if next_node in processed:
                    continue  # 已处理过，跳过

                new_total = current_total + next_node.weight
                new_path = current_path + [next_node]

                # 如果找到更短路径，更新并加入队列
                if new_total < distances[next_node]:
                    distances[next_node] = new_total
                    # 添加辅助标识（id(next_node)）确保堆能正确排序
                    heapq.heappush(heap, (new_total, id(next_node), next_node, new_path))

        # 无可达路径
        return float("inf"), []

    def get_path_directions(self, path: list[Node]) -> tuple[list[str], list[str]]:
        """
        根据路径节点列表生成移动方向列表（U/D/M）和节点类别列表
        U: 下一个节点在当前节点上方，D: 下方，M: 同一行
        返回：(方向列表, 节点类别列表)
        """
        directions = []
        # 提取路径中所有节点的类别
        class_list = [node.node_class for node in path]

        if len(path) < 2:
            return directions, class_list  # 路径长度不足，无方向，但仍返回类别列表

        for i in range(len(path) - 1):
            current_node = path[i]
            next_node = path[i + 1]

            # 获取当前节点和下一个节点的列内行位置
            _, _, current_pos = self.get_node_column_info(current_node)
            _, _, next_pos = self.get_node_column_info(next_node)

            if next_pos.value > current_pos.value:
                directions.append("U")  # 下一列更上方
            elif next_pos.value < current_pos.value:
                directions.append("D")  # 下一列更下方
            else:
                directions.append("M")  # 同一行

        return directions, class_list
