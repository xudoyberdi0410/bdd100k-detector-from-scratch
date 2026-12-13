"""Бенчмарк автоторможения перед пешеходами и велосипедистами по сценариям Euro NCAP AEB VRU.

Проверяется вся система целиком, как на настоящем краш-тесте: камера на капоте → YOLO →
оценка расстояния по плоскости дороги → трекинг → решение тормозить. Машина едет с постоянной
скоростью, пешеход или велосипедист выходит так, что без торможения удар неизбежен.
Считается, удалось ли избежать наезда и с какой скоростью был удар, баллы — по формуле
Euro NCAP (assessment protocol VRU v10.0.5, раздел 1.3.1).

Сценарии (обозначения Euro NCAP):
  CPFA-50  взрослый бежит (8 км/ч) с дальней стороны, удар в середину бампера
  CPNA-25  взрослый идёт (5 км/ч) с ближней стороны, удар в 25% ширины
  CPNA-75  то же, 75% ширины
  CPNC-50  ребёнок выбегает (5 км/ч) из-за двух припаркованных машин
  CPLA-25  взрослый идёт по полосе в ту же сторону (5 км/ч), смещение 25%
  CPLA-50  то же, 50%
  CBNA-50  велосипедист (15 км/ч) пересекает дорогу с ближней стороны
  CBFA-50  то же с дальней
  CBLA-50  велосипедист едет по полосе впереди (15 км/ч)
и два сценария без угрозы, где тормозить нельзя (ложные срабатывания):
  NOSTOP   пешеход подходит к краю дороги и останавливается за 3 с до проезда машины
  WALK     пешеход идёт по тротуару навстречу

Режимы восприятия (--perception):
  models/<папка NCNN>  YOLO на видеокарте (Vulkan)
  gt                   идеальный детектор: рамки из instance segmentation CARLA — потолок,
                       упирающийся уже не в нейросеть, а в оценку расстояния и логику торможения
  none                 без AEB — проверка, что сценарий действительно ведёт к наезду

  .venv/bin/python ncap.py run --perception models/run2_best_ncnn_model --size 960 544 --out results/ncap/run2
  .venv/bin/python ncap.py report results/ncap/*
"""
import argparse
import csv
import math
import queue
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

W, H, FOV = 1280, 720, 90
FOCAL = W / (2 * math.tan(math.radians(FOV) / 2))
CAM = (1.0, 1.5)  # x вперёд от центра машины и высота, как в demo.py
DT = 0.05
LATENCY_TICKS = 1  # решение применяется на следующем тике: 50 мс на кадр + YOLO (на RX 580 26 мс)

TOWN = "Town01"
# точка удара: road_id, lane_id, s — ровные прямые улицы Town01, 85 м прямо до точки удара,
# справа тротуар, слева встречная полоса и тротуар, препятствий в 7 м справа и 9 м слева нет
SITES = [(12, -1, 159.0), (15, -1, 204.0), (8, -1, 219.0)]

KMH = 1 / 3.6
SCENARIOS = {
    #          цель        скорость цели  откуда           смещение удара  скорости машины, км/ч
    "CPFA-50": ("adult", 8, "far", 0.50, range(10, 61, 10)),
    "CPNA-25": ("adult", 5, "near", 0.25, range(10, 61, 10)),
    "CPNA-75": ("adult", 5, "near", 0.75, range(10, 61, 10)),
    "CPNC-50": ("child", 5, "near_obstructed", 0.50, range(10, 61, 10)),
    "CPLA-25": ("adult", 5, "longitudinal", 0.25, range(20, 61, 10)),
    "CPLA-50": ("adult", 5, "longitudinal", 0.50, range(20, 61, 10)),
    "CBNA-50": ("bicycle", 15, "near", 0.50, range(10, 61, 10)),
    "CBFA-50": ("bicycle", 15, "far", 0.50, range(10, 61, 10)),
    "CBLA-50": ("bicycle", 15, "longitudinal", 0.50, range(30, 61, 10)),
    "NOSTOP": ("adult", 5, "near_stop", 0.0, range(20, 61, 20)),
    "WALK": ("adult", 5, "sidewalk", 0.0, range(20, 61, 20)),
}
THREAT_FREE = ("NOSTOP", "WALK")
# откуда выходит цель: расстояние от оси полосы, м (справа — тротуар, слева — за встречной полосой)
START_LAT = {"near": 5.0, "near_obstructed": 5.0, "far": 7.5, "near_stop": 5.0}

# логика AEB
A_BRAKE = 7.0  # на какое замедление рассчитываем торможение, м/с² (у Lincoln в CARLA ~8, см. calibrate)
T_REACT = 0.15  # запас на задержку и нарастание тормоза, с
MARGIN = 1.5  # остановиться за столько метров до цели
CORRIDOR = 0.4  # к половине ширины машины, м
VRU = {"pedestrian", "rider", "bicycle", "motorcycle"}

# теги семантики CARLA -> класс работы (для режима gt и разметки цели)
TAGS = {12: "pedestrian", 13: "rider", 18: "motorcycle", 19: "bicycle"}

WEATHER = {
    "day": dict(cloudiness=10, precipitation=0, sun_altitude_angle=60, fog_density=0),
    "night": dict(cloudiness=10, precipitation=0, sun_altitude_angle=-30, fog_density=2),
}


# ---------------------------------------------------------------- восприятие → торможение

def ground_point(box, cam_h):
    """Низ рамки на плоскости дороги -> (X вбок, Z вперёд) от камеры, м. None, если низ выше горизонта."""
    x1, y1, x2, y2 = box
    dy = y2 - H / 2
    if dy < 2:
        return None
    z = FOCAL * cam_h / dy
    x = ((x1 + x2) / 2 - W / 2) * z / FOCAL
    return x, z


class Tracker:
    """Ближайший сосед по земле, скорость — МНК по последним 0,5 с (не меньше 0,3 с: на 30 м ошибка
    в пиксель по низу рамки — почти метр, по трём кадрам скорость скачет на ±10 м/с)."""

    def __init__(self):
        self.tracks = []  # dict(hist=deque[(t, x, z)], hits=deque[bool])

    def update(self, t, points):
        for tr in self.tracks:
            tr["matched"] = False
        for x, z in points:
            best, bd = None, 1.5 + 0.08 * z
            for tr in self.tracks:
                if tr["matched"]:
                    continue
                _, px, pz = tr["hist"][-1]
                d = math.hypot(x - px, z - pz)
                if d < bd:
                    best, bd = tr, d
            if best is None:
                best = {"hist": deque(maxlen=10), "hits": deque(maxlen=3)}
                self.tracks.append(best)
            best["hist"].append((t, x, z))
            best["matched"] = True
        for tr in self.tracks:
            tr["hits"].append(tr["matched"])
        self.tracks = [tr for tr in self.tracks if any(tr["hits"])]

    def confirmed(self):
        for tr in self.tracks:
            if sum(tr["hits"]) >= 2:
                h = np.array(tr["hist"])
                if len(h) >= 6:
                    vx, vz = np.polyfit(h[:, 0], h[:, 1], 1)[0], np.polyfit(h[:, 0], h[:, 2], 1)[0]
                else:
                    vx, vz = 0.0, None
                yield h[-1, 1], h[-1, 2], vx, vz


class AEB:
    def __init__(self, half_width, cam_to_front, cam_h):
        self.half, self.cam_to_front, self.cam_h = half_width, cam_to_front, cam_h
        self.tracker = Tracker()

    def step(self, t, v_ego, dets):
        """dets: (класс, conf, x1, y1, x2, y2). Возвращает (тормозить, есть ли подтверждённая цель в коридоре)."""
        pts = [p for d in dets if d[0] in VRU for p in [ground_point(d[2:], self.cam_h)] if p]
        self.tracker.update(t, pts)
        brake = threat = False
        for x, z, vx, vz in self.tracker.confirmed():
            d = z - self.cam_to_front
            # скорость сближения не больше своей + 3 м/с, боковая — не больше 6 м/с (велосипед ~22 км/ч)
            v_close = min(-vz, v_ego + 3) if vz is not None else v_ego
            vx = max(-6.0, min(6.0, vx))
            if v_close < 0.3 or d < -1:
                continue
            ttc = max(d, 0) / v_close
            x_hit = x + vx * min(ttc, 3.0)
            if abs(x) < self.half + CORRIDOR or abs(x_hit) < self.half + CORRIDOR:
                threat = True
                if d < v_close ** 2 / (2 * A_BRAKE) + v_close * T_REACT + MARGIN:
                    brake = True
        return brake, threat


# ---------------------------------------------------------------- CARLA

def gt_boxes(seg):
    """Рамки видимых частей VRU из instance segmentation: {id актора (16 бит): (класс, x1, y1, x2, y2)}."""
    tag = seg[:, :, 2]
    mask = np.isin(tag, list(TAGS))
    if not mask.any():
        return {}
    inst = (seg[:, :, 1].astype(np.int32) << 8) | seg[:, :, 0]
    out = {}
    ys, xs = np.nonzero(mask)
    ids, tg = inst[ys, xs], tag[ys, xs]
    for k in np.unique(ids):
        sel = ids == k
        if sel.sum() < 20:
            continue
        cls = TAGS[int(np.bincount(tg[sel]).argmax())]
        out[int(k)] = (cls, int(xs[sel].min()), int(ys[sel].min()), int(xs[sel].max()), int(ys[sel].max()))
    return out


def target_box(gts, cam_tf, target):
    """Рамка цели среди рамок разметки: та, в которую попадает проекция центра цели."""
    c = target.get_transform().transform(target.bounding_box.location)
    m = np.array(cam_tf.get_inverse_matrix())
    x, y, z = (m @ np.array([c.x, c.y, c.z, 1.0]))[:3]  # камера CARLA: x вперёд, y вправо, z вверх
    if x < 0.5:
        return None
    u, v = W / 2 + FOCAL * y / x, H / 2 - FOCAL * z / x
    inside = [b for b in gts.values() if b[1] - 5 <= u <= b[3] + 5 and b[2] - 5 <= v <= b[4] + 5]
    if not inside:
        return None
    return min(inside, key=lambda b: abs((b[1] + b[3]) / 2 - u) + abs((b[2] + b[4]) / 2 - v))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def vec(v):
    return np.array([v.x, v.y, v.z])


class Bench:
    def __init__(self, args):
        import carla
        self.carla = carla
        self.args = args
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(120.0)
        world = self.client.get_world()
        if not world.get_map().name.endswith(TOWN):
            world = self.client.load_world(TOWN)
        self.world = world
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, DT
        world.apply_settings(s)
        self.map = world.get_map()
        self.bp = world.get_blueprint_library()
        # убрать с карты всё, что ездит и ходит, в том числе хвосты упавших прогонов
        left = [a for a in world.get_actors() if a.type_id.split(".")[0] in ("vehicle", "walker", "sensor", "controller")]
        self.client.apply_batch_sync([carla.command.DestroyActor(a) for a in left], True)
        for _ in range(3):
            world.tick()

    def set_light(self, light):
        carla = self.carla
        self.world.set_weather(carla.WeatherParameters(**WEATHER[light]))
        lm = self.world.get_lightmanager()
        street = lm.get_all_lights(carla.LightGroup.Street)
        (lm.turn_on if light == "night" else lm.turn_off)(street)
        self.light = light

    def site(self, i):
        road, lane, s = SITES[i % len(SITES)]
        return self.map.get_waypoint_xodr(road, lane, s)

    def spawn(self, bp_id, tf, physics=True):
        """physics=False — статичный актёр: ставится вдали и переносится на место (проверка столкновений
        при спавне не пускает машину, задевающую бордюр)."""
        bp = self.bp.find(bp_id)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "scenario")
        if physics:
            a = self.world.try_spawn_actor(bp, tf)
        else:
            far = self.carla.Transform(tf.location + self.carla.Location(z=500), tf.rotation)
            a = self.world.try_spawn_actor(bp, far)
            if a is not None:
                a.set_simulate_physics(False)
                a.set_transform(tf)
        if a is None:
            raise RuntimeError(f"не удалось поставить {bp_id} в {tf.location}")
        return a

    def run(self, scen, v_kmh, perception, det, site_i=0, record=None):
        carla = self.carla
        kind, v_t_kmh, mode, offset, _ = SCENARIOS[scen]
        v, v_t = v_kmh * KMH, v_t_kmh * KMH
        rng = random.Random(hash((scen, v_kmh, site_i)) & 0xFFFF)

        wp = self.site(site_i)
        f = vec(wp.transform.get_forward_vector())
        r = vec(wp.transform.get_right_vector())
        f[2] = r[2] = 0
        c0 = vec(wp.transform.location)
        yaw = wp.transform.rotation.yaw

        def tf(p, yaw_deg, dz=0.3):
            return carla.Transform(carla.Location(*(p[:2]), p[2] + dz), carla.Rotation(yaw=yaw_deg))

        actors, sensors = [], []
        try:
            ego = self.spawn("vehicle.lincoln.mkz_2020", tf(c0 - f * 150, yaw))  # временно подальше
            actors.append(ego)
            ext = ego.bounding_box.extent
            half_w, front = ext.y, ext.x + ego.bounding_box.location.x

            # где окажется цель в момент удара (если машина не тормозит)
            lat_hit = half_w - offset * 2 * half_w  # ближняя сторона справа (правостороннее движение)
            hit = c0 + r * lat_hit

            # цель
            if kind == "bicycle":
                t_bp = rng.choice(["vehicle.diamondback.century", "vehicle.gazelle.omafiets", "vehicle.bh.crossbike"])
            elif kind == "child":
                t_bp = rng.choice(["walker.pedestrian.0009", "walker.pedestrian.0010", "walker.pedestrian.0011",
                                   "walker.pedestrian.0012", "walker.pedestrian.0013", "walker.pedestrian.0014"])
            else:
                t_bp = f"walker.pedestrian.{rng.choice([1, 2, 3, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20, 21, 26, 27]):04d}"

            if mode in ("near", "near_obstructed", "near_stop"):
                t_dir, t_start = -r, c0 + r * START_LAT[mode]
                t_dist = START_LAT[mode] - lat_hit if mode != "near_stop" else START_LAT[mode] - (wp.lane_width / 2 + 0.6)
            elif mode == "far":
                t_dir, t_start = r, c0 - r * START_LAT[mode]
                t_dist = START_LAT[mode] + lat_hit
            elif mode == "sidewalk":  # навстречу по тротуару, 4 м правее оси полосы
                t_dir, t_start, t_dist = -f, c0 + r * (wp.lane_width / 2 + 2.5) + f * 30, 60.0
            else:  # longitudinal: стоит/идёт впереди по полосе
                t_dir, t_start, t_dist = f, hit, 200.0
            t_yaw = math.degrees(math.atan2(t_dir[1], t_dir[0]))

            # время до удара и стартовые расстояния
            if mode == "longitudinal":
                gap0 = max((v - v_t) * 4.0, 8.0)  # TTC 4 с
                t_hit = gap0 / (v - v_t)
                ego_start = c0 - f * (gap0 + front)
                t_go = 0.0
            else:
                t_walk = (t_dist if mode in ("near", "near_obstructed", "far") else 0.0) / v_t  # путь до точки удара
                t_hit = max(4.0, t_walk + 1.0)
                ego_start = c0 - f * (v * t_hit + front)
                t_go = t_hit - t_walk
                if mode == "near_stop":  # дойти до бордюра за 3 с до проезда
                    t_go = max(0.0, t_hit - 3.0 - t_dist / v_t)
            ego.set_transform(tf(ego_start, yaw, 0.2))

            target = self.spawn(t_bp, tf(t_start, t_yaw, 1.0 if kind != "bicycle" else 0.3))
            actors.append(target)
            if kind == "bicycle":
                target.apply_control(carla.VehicleControl(hand_brake=True))

            if mode == "near_obstructed":  # две машины у бордюра, ребёнок выходит между ними
                for bp_id, df in [("vehicle.ford.crown", 3.6), ("vehicle.nissan.patrol_2021", -3.8)]:
                    car = self.spawn(bp_id, tf(c0 - f * 300, yaw), physics=False)
                    actors.append(car)
                    # борт припаркованной машины в 1 м от борта ego (полоса узкая — колёса на бордюре)
                    p = c0 + r * (half_w + 1.0 + car.bounding_box.extent.y) + f * df
                    car.set_transform(tf(p, yaw, 0.15))

            if self.light == "night":
                lights = carla.VehicleLightState(carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam)
                ego.set_light_state(lights)
                if kind == "bicycle":
                    target.set_light_state(lights)

            # камеры
            qs = {}
            for name in ("sensor.camera.rgb", "sensor.camera.instance_segmentation"):
                cb = self.bp.find(name)
                cb.set_attribute("image_size_x", str(W))
                cb.set_attribute("image_size_y", str(H))
                cb.set_attribute("fov", str(FOV))
                cam = self.world.spawn_actor(cb, carla.Transform(carla.Location(x=CAM[0], z=CAM[1])), attach_to=ego)
                q = queue.Queue()
                cam.listen(q.put)
                sensors.append(cam)
                qs[name] = q

            # дать всему встать на землю
            ego.apply_control(carla.VehicleControl(hand_brake=True))
            for _ in range(15):
                self.world.tick()
                for q in qs.values():
                    q.get(timeout=20)
            ego.apply_control(carla.VehicleControl(throttle=0, brake=0, hand_brake=False))

            # высота камеры над дорогой — по факту
            cam_z = sensors[0].get_transform().location.z - c0[2]
            aeb = AEB(half_w, front - CAM[0], cam_z)
            writer = None
            if record:
                import cv2
                writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), int(1 / DT), (W, H))

            t, braking, pending = 0.0, False, deque([False] * LATENCY_TICKS)
            out = dict(collided=False, v_impact=0.0, aeb_ttc=None, first_det_ttc=None,
                       crit_frames=0, crit_hits=0, min_gap=1e9, false_brake=False, cam_h=round(cam_z, 2))
            ped_started = False
            while True:
                # движение цели
                if not ped_started and t >= t_go:
                    ped_started = True
                if kind == "bicycle":
                    if ped_started:
                        target.apply_control(carla.VehicleControl(hand_brake=False))
                        target.set_target_velocity(carla.Vector3D(*(t_dir * v_t)))
                else:
                    walked = np.dot(vec(target.get_location()) - t_start, t_dir)
                    go = ped_started and walked < t_dist
                    target.apply_control(carla.WalkerControl(direction=carla.Vector3D(*t_dir), speed=v_t if go else 0.0))

                # машина: постоянная скорость, пока AEB не сработал
                if not braking:
                    ego.set_target_velocity(carla.Vector3D(*(f * v)))
                    ego.apply_control(carla.VehicleControl(throttle=0, brake=0))
                else:
                    ego.apply_control(carla.VehicleControl(throttle=0, brake=1.0))

                self.world.tick()
                t += DT
                rgb = qs["sensor.camera.rgb"].get(timeout=20)
                seg = qs["sensor.camera.instance_segmentation"].get(timeout=20)
                bgr = np.frombuffer(rgb.raw_data, np.uint8).reshape(H, W, 4)[:, :, :3].copy()
                segm = np.frombuffer(seg.raw_data, np.uint8).reshape(H, W, 4)
                gts = gt_boxes(segm)

                # геометрия: где цель относительно бампера
                pe, pt = vec(ego.get_location()), vec(target.get_location())
                fe = vec(ego.get_transform().get_forward_vector())
                fe[2] = 0
                fe /= np.linalg.norm(fe)
                re = np.array([-fe[1], fe[0], 0])
                dx, dy = np.dot(pt - pe, fe), np.dot(pt - pe, re)
                te = target.bounding_box.extent
                t_half_x = max(te.x, te.y) if kind == "bicycle" else 0.3
                gap = dx - front - t_half_x
                v_now = float(np.linalg.norm(vec(ego.get_velocity())[:2]))
                out["min_gap"] = min(out["min_gap"], gap)
                in_lane = abs(dy) < half_w + t_half_x
                if in_lane and gap <= 0 and dx > -front:
                    out["collided"] = True
                    out["v_impact"] = v_now
                    break

                # восприятие
                if perception == "none":
                    dets = []
                elif perception == "gt":
                    dets = [(c, 1.0, x1, y1, x2, y2) for c, x1, y1, x2, y2 in gts.values()]
                else:
                    dets = det(bgr)

                brake_now, threat = aeb.step(t, v_now, dets) if perception != "none" else (False, False)
                # истинное TTC цели (если машина не тормозит)
                true_ttc = gap / v_now if v_now > 0.1 and gap > 0 else None
                tgt_box = target_box(gts, sensors[0].get_transform(), target)
                critical = scen not in THREAT_FREE and true_ttc is not None and true_ttc < 3.0 and tgt_box \
                    and (tgt_box[4] - tgt_box[2]) >= 10
                if critical:
                    out["crit_frames"] += 1
                    hit_det = any(d[0] in VRU and iou(d[2:], tgt_box[1:]) >= 0.3 for d in dets)
                    out["crit_hits"] += hit_det
                if threat and out["first_det_ttc"] is None and true_ttc is not None:
                    out["first_det_ttc"] = round(true_ttc, 2)

                pending.append(brake_now)
                if pending.popleft() and not braking:
                    braking = True
                    out["aeb_ttc"] = round(true_ttc, 2) if true_ttc else 0.0
                    if scen in THREAT_FREE:
                        out["false_brake"] = True

                if writer:
                    import cv2
                    from detector import draw
                    draw(bgr, [d for d in dets if d[0] in VRU] if perception != "gt" else [])
                    if tgt_box:  # рамка цели из разметки: зелёная — найдена, красная — пропуск (в крит. зоне)
                        col = (0, 255, 0) if not critical or hit_det else (0, 0, 255)
                        cv2.rectangle(bgr, tgt_box[1:3], tgt_box[3:5], col, 1)
                    if true_ttc is not None and true_ttc < 9.9:
                        cv2.putText(bgr, f"TTC {true_ttc:.1f}s", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 200, 255) if true_ttc < 3 else (255, 255, 255), 2)
                    txt = f"{scen} {v_kmh} km/h  {self.light}  v={v_now / KMH:4.1f}  {'AEB!' if braking else ''}"
                    cv2.putText(bgr, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if braking else (255, 255, 255), 2)
                    writer.write(bgr)

                # конец без удара
                if braking and v_now < 0.05:
                    break
                if dx < -front - 2:  # цель позади
                    break
                if t > t_hit + 5.0:
                    break
            if writer:
                writer.release()
            out["v_impact"] = round(out["v_impact"] / KMH, 1)
            out["min_gap"] = round(out["min_gap"], 2)
            return out
        finally:
            for s in sensors:
                s.stop()
                s.destroy()
            self.client.apply_batch_sync([self.carla.command.DestroyActor(a) for a in actors], True)
            for _ in range(3):  # в синхронном режиме удаление доходит до мира только после тика
                self.world.tick()


def ncap_score(v_test, collided, v_impact):
    """Доля баллов за одну скорость: до 40 км/ч — по снижению скорости, выше — зачёт при снижении на 20 км/ч."""
    if not collided:
        return 1.0
    if v_test <= 40:
        return max(0.0, (v_test - v_impact) / v_test)
    return 1.0 if v_test - v_impact >= 20 else 0.0


def cmd_run(args):
    det = None
    name = args.perception
    if args.perception not in ("gt", "none"):
        from detector import Detector
        det = Detector(args.perception, size=tuple(args.size), conf=args.conf)
        print("Детектор:", "Vulkan (GPU)" if det.on_gpu else "CPU", flush=True)
        name = Path(args.perception).name
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "runs.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as fh:
            done = {(r["light"], r["scenario"], int(r["speed"]), int(r["site"])) for r in csv.DictReader(fh)}
    bench = Bench(args)
    fields = ["perception", "light", "scenario", "speed", "site", "collided", "v_impact", "score", "aeb_ttc",
              "first_det_ttc", "crit_frames", "crit_hits", "min_gap", "false_brake", "cam_h", "sec"]
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fields)
        if new:
            wr.writeheader()
        for light in args.light:
            bench.set_light(light)
            for scen in args.scenarios:
                for v_kmh in (args.speeds or SCENARIOS[scen][4]):
                    for site in args.sites:
                        if (light, scen, v_kmh, site) in done:
                            continue
                        t0 = time.time()
                        rec = None
                        if args.record:
                            rec = str(out_dir / f"{light}_{scen}_{v_kmh}_{site}.mp4")
                        res = bench.run(scen, v_kmh, args.perception, det, site, rec)
                        score = "" if scen in THREAT_FREE else round(ncap_score(v_kmh, res["collided"], res["v_impact"]), 3)
                        row = dict(perception=name, light=light, scenario=scen, speed=v_kmh, site=site, score=score,
                                   sec=round(time.time() - t0, 1), **res)
                        wr.writerow(row)
                        fh.flush()
                        print(f"{light:5} {scen:8} {v_kmh:2} км/ч  "
                              f"{'НАЕЗД ' + str(res['v_impact']) + ' км/ч' if res['collided'] else 'избежал'}"
                              f"  AEB TTC {res['aeb_ttc']}  обнаружен TTC {res['first_det_ttc']}"
                              f"  крит. кадры {res['crit_hits']}/{res['crit_frames']}  {row['sec']} с", flush=True)


def cmd_report(args):
    import pandas as pd
    df = pd.concat([pd.read_csv(Path(d) / "runs.csv") for d in args.dirs])
    threat = df[~df.scenario.isin(THREAT_FREE)].copy()
    threat["avoided"] = ~threat.collided
    print("\nДоля баллов Euro NCAP (1.0 — наезд предотвращён на всех скоростях):")
    t = threat.pivot_table(index="scenario", columns=["perception", "light"], values="score", aggfunc="mean").round(2)
    print(t.to_string())
    print("\nПредотвращено наездов, %:")
    print((threat.pivot_table(index="perception", columns="light", values="avoided", aggfunc="mean") * 100).round(0).to_string())
    print("\nRecall цели в критической зоне (TTC < 3 с), %:")
    g = threat.groupby(["perception", "light"])[["crit_hits", "crit_frames"]].sum()
    print((g.crit_hits / g.crit_frames * 100).round(1).unstack().to_string())
    fp = df[df.scenario.isin(THREAT_FREE)]
    if len(fp):
        print("\nЛожные торможения (сценарии без угрозы), %:")
        print((fp.pivot_table(index="perception", columns="light", values="false_brake", aggfunc="mean") * 100).round(0).to_string())
    if args.csv:
        t.to_csv(args.csv)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--perception", required=True, help="папка NCNN-модели, gt или none")
    r.add_argument("--size", type=int, nargs=2, default=(640, 640))
    r.add_argument("--conf", type=float, default=0.3)
    r.add_argument("--out", required=True)
    r.add_argument("--light", nargs="+", default=["day", "night"])
    r.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    r.add_argument("--speeds", type=int, nargs="+", default=None)
    r.add_argument("--sites", type=int, nargs="+", default=[0])
    r.add_argument("--record", action="store_true", help="видео каждого прогона")
    p = sub.add_parser("report")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--csv", default=None)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
