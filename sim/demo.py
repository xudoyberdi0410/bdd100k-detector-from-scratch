"""Демо: машина в CARLA едет по городу, YOLO11 на RX 580 находит пешеходов и ТС.

Сначала запустить сервер: $CARLA_ROOT/CarlaUE4.sh -vulkan -quality-level=Low (или ./run.sh — поднимет сам)
Потом: .venv/bin/python demo.py [--model models/...] [--record out.mp4]

Клавиши:
  P        автопилот вкл/выкл (без автопилота — WASD/стрелки, пробел — тормоз)
  N        погода: день → закат → дождь → ночь → ночь с дождём
  B        автоторможение перед пешеходом вкл/выкл
  C        другая камера (капот / сверху сзади)
  Esc      выход
"""
import argparse
import queue
import random
import time
from collections import Counter, deque

import carla
import cv2
import numpy as np
import pygame

from detector import CLASSES, Detector, draw

W, H = 1280, 720

WEATHERS = [
    ("день", carla.WeatherParameters.ClearNoon),
    ("закат", carla.WeatherParameters.ClearSunset),
    ("дождь", carla.WeatherParameters.HardRainNoon),
    ("ночь", carla.WeatherParameters(cloudiness=10, precipitation=0, sun_altitude_angle=-30, fog_density=2)),
    ("ночь, дождь", carla.WeatherParameters(cloudiness=90, precipitation=60, precipitation_deposits=60,
                                            wetness=80, sun_altitude_angle=-30, fog_density=10)),
]
CAMERAS = [
    ("капот", carla.Transform(carla.Location(x=1.0, z=1.5))),  # как видеорегистратор BDD100K
    ("сзади", carla.Transform(carla.Location(x=-6.0, z=3.0), carla.Rotation(pitch=-12))),
]


def spawn_traffic(world, client, tm, n_vehicles, n_walkers):
    bp = world.get_blueprint_library()
    actors, controllers = [], []

    # машины, грузовики, автобусы, мотоциклы, велосипеды
    spawns = world.get_map().get_spawn_points()
    random.shuffle(spawns)
    vehicle_bps = bp.filter("vehicle.*")
    for t in spawns[:n_vehicles]:
        v = world.try_spawn_actor(random.choice(vehicle_bps), t)
        if v:
            v.set_autopilot(True, tm.get_port())
            tm.update_vehicle_lights(v, True)
            actors.append(v)

    # пешеходы с ИИ, часть переходит дорогу
    walker_bps = bp.filter("walker.pedestrian.*")
    batch = []
    for _ in range(n_walkers):
        loc = world.get_random_location_from_navigation()
        if loc:
            w_bp = random.choice(walker_bps)
            if w_bp.has_attribute("is_invincible"):
                w_bp.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(w_bp, carla.Transform(loc)))
    walkers = [world.get_actor(r.actor_id) for r in client.apply_batch_sync(batch, True) if not r.error]
    ctrl_bp = bp.find("controller.ai.walker")
    res = client.apply_batch_sync([carla.command.SpawnActor(ctrl_bp, carla.Transform(), w) for w in walkers], True)
    controllers = [world.get_actor(r.actor_id) for r in res if not r.error]
    world.set_pedestrians_cross_factor(0.3)
    world.tick()
    for c in controllers:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.2 + random.random())
    return actors + walkers, controllers


def manual_control(keys, control):
    control.throttle = 0.6 if keys[pygame.K_w] or keys[pygame.K_UP] else 0.0
    control.brake = 1.0 if keys[pygame.K_SPACE] else 0.0
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        control.reverse, control.throttle = True, 0.4
    else:
        control.reverse = False
    steer = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
    control.steer = 0.5 * steer
    return control


def pedestrian_ahead(dets):
    """Пешеход в коридоре перед машиной и достаточно близко (высота рамки > 18% кадра)."""
    for name, conf, x1, y1, x2, y2 in dets:
        if name in ("pedestrian", "rider", "bicycle") and (y2 - y1) > 0.18 * H:
            cx = (x1 + x2) / 2
            if 0.3 * W < cx < 0.7 * W:
                return True
    return False


def hud(img, lines, warning=None):
    pad = 10
    box_h = 22 * len(lines) + pad
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (330, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (text, swatch) in enumerate(lines):
        y, x = 22 + 22 * i, pad
        if swatch:  # цвет класса квадратиком, текст белый — тёмные цвета на чёрном не читаются
            cv2.rectangle(img, (pad, y - 12), (pad + 12, y), swatch, -1)
            x += 20
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if warning:
        (tw, th), _ = cv2.getTextSize(warning, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
        x = (W - tw) // 2
        cv2.rectangle(img, (x - 16, H - 90 - th), (x + tw + 16, H - 70), (0, 0, 200), -1)
        cv2.putText(img, warning, (x, H - 82), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/run1_best_ncnn_model", help="или models/yolo11s_ncnn_model (COCO)")
    ap.add_argument("--size", type=int, nargs=2, default=(640, 640), help="вход сети, кратно 32")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--map", default=None, help="например Town10HD_Opt, Town03")
    ap.add_argument("--vehicles", type=int, default=40)
    ap.add_argument("--walkers", type=int, default=80)
    ap.add_argument("--record", default=None, help="записать видео в файл .mp4")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--weather", type=int, default=0, help="начальная погода: 0 день, 1 закат, 2 дождь, 3 ночь, 4 ночь с дождём")
    ap.add_argument("--frames", type=int, default=0, help="выйти после N кадров (для проверки)")
    ap.add_argument("--tm-port", type=int, default=8100, help="порт Traffic Manager")
    args = ap.parse_args()

    det = Detector(args.model, size=tuple(args.size), conf=args.conf)
    print("Детектор:", "Vulkan (GPU)" if det.on_gpu else "CPU")

    client = carla.Client(args.host, 2000)
    client.set_timeout(60.0)
    world = client.load_world(args.map) if args.map else client.get_world()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(2.5)

    actors, controllers, camera = [], [], None
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("CARLA + YOLO11 — обнаружение пешеходов и ТС")
    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H)) if args.record else None

    try:
        bp = world.get_blueprint_library()
        ego_bp = bp.find("vehicle.lincoln.mkz_2020")
        ego_bp.set_attribute("role_name", "hero")
        spawns = world.get_map().get_spawn_points()
        random.shuffle(spawns)
        ego = next(a for a in (world.try_spawn_actor(ego_bp, t) for t in spawns) if a)
        actors.append(ego)
        ego.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(ego, 0)

        others, controllers = spawn_traffic(world, client, tm, args.vehicles, args.walkers)
        actors += others
        print(f"Машин: {sum(a.type_id.startswith('vehicle') for a in others)}, пешеходов: {len(controllers)}")

        cam_bp = bp.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(W))
        cam_bp.set_attribute("image_size_y", str(H))
        cam_bp.set_attribute("fov", "90")
        frames = queue.Queue()
        cam_idx = 0
        camera = world.spawn_actor(cam_bp, CAMERAS[cam_idx][1], attach_to=ego)
        camera.listen(frames.put)

        weather_idx = args.weather
        world.set_weather(WEATHERS[weather_idx][1])
        autopilot, auto_brake = True, True
        ap_engaged = True  # что сейчас реально включено в Traffic Manager
        control = carla.VehicleControl()
        fps_hist, inf_hist = deque(maxlen=30), deque(maxlen=30)
        braking_until = 0.0
        t_prev = time.perf_counter()
        running = True
        frame_no = 0

        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    running = False
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_p:
                    autopilot = not autopilot
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_n:
                    weather_idx = (weather_idx + 1) % len(WEATHERS)
                    world.set_weather(WEATHERS[weather_idx][1])
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_b:
                    auto_brake = not auto_brake
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_c:
                    cam_idx = (cam_idx + 1) % len(CAMERAS)
                    camera.stop()
                    camera.destroy()
                    camera = world.spawn_actor(cam_bp, CAMERAS[cam_idx][1], attach_to=ego)
                    camera.listen(frames.put)

            frame_no += 1
            if args.frames and frame_no > args.frames:
                break
            world.tick()
            image = frames.get(timeout=10.0)
            while not frames.empty():  # после смены камеры могли накопиться кадры
                image = frames.get()
            bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(H, W, 4)[:, :, :3].copy()

            t0 = time.perf_counter()
            dets = det(bgr)
            inf_hist.append(time.perf_counter() - t0)

            # автоторможение по детекции (только с камеры на капоте)
            warning = None
            now = time.perf_counter()
            if auto_brake and cam_idx == 0 and pedestrian_ahead(dets):
                braking_until = now + 1.0
            braking = now < braking_until
            want_ap = autopilot and not braking
            if want_ap != ap_engaged:
                ego.set_autopilot(want_ap, tm.get_port())
                ap_engaged = want_ap
            if braking:
                warning = "ПЕШЕХОД! ТОРМОЖЕНИЕ"
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            elif not autopilot:
                ego.apply_control(manual_control(pygame.key.get_pressed(), control))

            draw(bgr, dets)
            fps_hist.append(now - t_prev)
            t_prev = now
            v = ego.get_velocity()
            speed = 3.6 * (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
            counts = Counter(d[0] for d in dets)
            lines = [
                (f"FPS {len(fps_hist) / sum(fps_hist):.0f} | YOLO {1000 * np.mean(inf_hist):.0f} мс "
                 f"({'GPU' if det.on_gpu else 'CPU'})", None),
                (f"{speed:.0f} км/ч | {'автопилот' if autopilot else 'ручное'} | {WEATHERS[weather_idx][0]}",
                 None),
                (f"автотормоз: {'вкл' if auto_brake else 'выкл'}", None),
            ] + [(f"{name}: {counts.get(name, 0)}", color) for name, color in CLASSES.items()]
            hud(bgr, lines, warning)

            if writer:
                writer.write(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb.tobytes(), (W, H), "RGB"), (0, 0))
            pygame.display.flip()
    finally:
        if writer:
            writer.release()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        if camera:
            camera.stop()
            camera.destroy()
        for c in controllers:
            c.stop()
        client.apply_batch([carla.command.DestroyActor(a) for a in controllers + actors])
        pygame.quit()


if __name__ == "__main__":
    main()
