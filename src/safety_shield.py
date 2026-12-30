import numpy as np

from src.config import SPEED_CHANGES


def ego_speed(env):
    ego = env.unwrapped.vehicle
    return 0.0 if ego is None else float(ego.speed)


def ego_target_speed(env, obs):
    ego = env.unwrapped.vehicle
    if ego is None:
        return float(np.linalg.norm(np.asarray(obs[0][3:5], dtype=float)))
    return float(ego.target_speed)


class SafetySheild:
    """Trajectory-aware, braking-distance-aware heuristic shield.

    Ego speed is propagated toward each candidate target speed with bounded
    acceleration/deceleration. The resulting travelled distance is projected
    along the current lane and available route. Other vehicles use constant
    velocity. Vehicle bodies are conservatively approximated by bounding
    circles. This is a heuristic predictor, not a formal safety guarantee.
    """

    def __init__(
        self,
        target_speeds=(0.0, 4.5, 9.0),
        horizon=2.0,
        safe_distance=3.5,
        prediction_dt=0.1,
        geometry_margin=1.0,
        max_deceleration=4.0,
        max_acceleration=3.0,
        reaction_time=0.2,
    ):
        self.target_speeds = np.asarray(target_speeds, dtype=float)
        self.horizon = float(horizon)
        self.safety_distance = float(safe_distance)
        self.prediction_dt = float(prediction_dt)
        self.geometry_margin = float(geometry_margin)
        self.max_deceleration = float(max_deceleration)
        self.max_acceleration = float(max_acceleration)
        self.reaction_time = float(reaction_time)
        self.interventions = 0
        self.total_checks = 0
        self.last_proposed_min_distance = float('inf')
        self.last_proposed_min_clearance = float('inf')
        self.last_proposed_braking_distance = 0.0
        self.last_proposed_closest_vehicle = None
        self.last_executed_action = None
        self.last_executed_min_clearance = float('inf')
        self.last_intervened = False
        self.last_all_actions_unsafe = False
        self.last_prediction_mode = 'unavailable'
        self.last_proposed_prediction_mode = 'unavailable'

    def predicted_target_speed(self, current_speed, action, held_target_speed):
        """Predict target speed after applying the relative action to its setpoint."""
        action = int(action)
        if action < 0 or action >= len(SPEED_CHANGES):
            raise ValueError(
                f"Invalid action {action}; expected an integer from 0 to {len(SPEED_CHANGES) - 1}."
            )
        requested_speed = float(held_target_speed) + float(SPEED_CHANGES[action])
        requested_speed = float(np.clip(
            requested_speed, np.min(self.target_speeds), np.max(self.target_speeds)
        ))
        return float(self.target_speeds[np.argmin(np.abs(self.target_speeds - requested_speed))])

    @staticmethod
    def _unit_heading(vehicle):
        heading = np.array([np.cos(float(vehicle.heading)), np.sin(float(vehicle.heading))])
        norm = np.linalg.norm(heading)
        return heading / norm if norm > 1e-9 else np.array([1.0, 0.0])

    @staticmethod
    def _vehicle_radius(vehicle):
        length = float(getattr(vehicle, 'LENGTH', getattr(vehicle, 'length', 5.0)))
        width = float(getattr(vehicle, 'WIDTH', getattr(vehicle, 'width', 2.0)))
        return 0.5 * float(np.hypot(length, width))

    def _route_lane_sequence(self, ego):
        current = getattr(ego, 'lane_index', None)
        if current is None:
            return []
        route = list(getattr(ego, 'route', None) or [])
        if not route:
            return [current]
        try:
            return route[route.index(current):]
        except ValueError:
            return [current] + route

    def _speed_profile(self, current_speed, target_speed, times):
        """Return speed and travelled distance at each prediction time."""
        current = max(0.0, float(current_speed))
        target = max(0.0, float(target_speed))
        speeds = [current]
        distances = [0.0]
        t_prev = float(times[0])
        for t in times[1:]:
            dt = max(0.0, float(t) - t_prev)
            delta = target - current #put up
            if delta < 0:
                acceleration = -self.max_deceleration
            elif delta > 0:
                acceleration = self.max_acceleration
            else:
                acceleration = 0.0
            next_speed = current + acceleration * dt
            if acceleration < 0:
                next_speed = max(target, next_speed, 0.0)
            elif acceleration > 0:
                next_speed = min(target, next_speed)
            travelled = 0.5 * (current + next_speed) * dt # d= (vi + vf)/2 *t
            distances.append(distances[-1] + travelled)
            speeds.append(next_speed)
            current = next_speed
            t_prev = float(t)
        return np.asarray(speeds), np.asarray(distances)

    def _braking_distance(self, current_speed, target_speed):
        v = max(0.0, float(current_speed))
        target = max(0.0, float(target_speed))
        if v <= target:
            return 0.0
        physical = (v * v - target * target) / (2.0 * max(self.max_deceleration, 1e-6))
        return max(0.0, physical) + v * self.reaction_time # d= physical + v * t

    def _lane_positions_for_distances(self, env, distances):
        ego = env.unwrapped.vehicle
        road = getattr(env.unwrapped, 'road', None)
        network = getattr(road, 'network', None)
        if ego is None or network is None:
            return None
        lane_sequence = self._route_lane_sequence(ego)
        if not lane_sequence:
            return None
        try:
            first_lane = network.get_lane(lane_sequence[0])
            longitudinal, lateral = first_lane.local_coordinates(np.asarray(ego.position, dtype=float)) # it tells how far the lane the vehicle has travelled or how far it is from the center
            lane_lengths = [float(network.get_lane(idx).length) for idx in lane_sequence]
            if not np.isfinite(longitudinal) or not np.isfinite(lateral):
                return None
        except Exception:
            return None

        positions = []
        for distance in distances:
            lane_i = 0
            s = float(longitudinal) + float(distance)
            while lane_i < len(lane_sequence) - 1 and s > lane_lengths[lane_i]:
                s -= lane_lengths[lane_i]
                lane_i += 1
            lane = network.get_lane(lane_sequence[lane_i])
            s = float(np.clip(s, 0.0, lane_lengths[lane_i]))
            try:
                positions.append(np.asarray(lane.position(s, lateral), dtype=float))
            except Exception:
                return None
        return np.asarray(positions)

    def _evaluate_candidate(self, obs, target_speed, current_speed, env=None):
        times = np.arange(0.0, self.horizon + self.prediction_dt / 2, self.prediction_dt)
        speeds, travelled = self._speed_profile(current_speed, target_speed, times)
        braking_distance = self._braking_distance(current_speed, target_speed)

        if env is not None and getattr(env.unwrapped, 'vehicle', None) is not None:
            unwrapped = env.unwrapped
            ego = unwrapped.vehicle
            ego_positions = self._lane_positions_for_distances(env, travelled)
            if ego_positions is None:
                ego_positions = np.asarray([
                    np.asarray(ego.position, dtype=float)
                    + self._unit_heading(ego) * d for d in travelled
                ])
                mode = 'straight-fallback'
            else:
                mode = 'lane-route-braking'
            ego_radius = self._vehicle_radius(ego)
            other_data = []
            for vehicle_id, vehicle in enumerate(getattr(unwrapped.road, 'vehicles', [])):
                if vehicle is ego:
                    continue
                try:
                    other_data.append((vehicle_id, np.asarray(vehicle.position, dtype=float),
                                       np.asarray(vehicle.velocity, dtype=float),
                                       self._vehicle_radius(vehicle)))
                except (AttributeError, TypeError, ValueError):
                    continue
        else:
            ego_row = np.asarray(obs[0], dtype=float)
            if ego_row[0] < 0.5:
                return float('inf'), float('inf'), None, 'observation-fallback', braking_distance
            ego_pos = ego_row[1:3]
            ego_vel = ego_row[3:5]
            velocity_norm = np.linalg.norm(ego_vel)
            direction = ego_vel / velocity_norm if velocity_norm > 1e-6 else ego_row[5:7]
            ego_positions = np.asarray([ego_pos + direction * d for d in travelled])
            ego_radius = 2.7
            other_data = []
            for vehicle_id, row in enumerate(np.asarray(obs)[1:], start=1):
                if row[0] >= 0.5:
                    other_data.append((vehicle_id, np.asarray(row[1:3]),
                                       np.asarray(row[3:5]), 2.7))
            mode = 'observation-fallback'

        min_center_distance = float('inf')
        min_clearance = float('inf')
        closest_id = None
        for vehicle_id, other_pos, other_vel, other_radius in other_data:
            required_center_distance = (
                self.safety_distance +
                ego_radius + other_radius + self.geometry_margin
            )
            for k, t in enumerate(times):
                other_future = other_pos + other_vel * float(t)
                center_distance = float(np.linalg.norm(other_future - ego_positions[k]))
                clearance = center_distance - required_center_distance
                if clearance < min_clearance:
                    min_clearance = clearance
                    min_center_distance = center_distance
                    closest_id = vehicle_id
        return min_clearance, min_center_distance, closest_id, mode, braking_distance

    def is_safe(self, obs, target_speed, env=None, current_speed=None):
        speed = ego_speed(env) if current_speed is None and env is not None else (current_speed or 0.0)
        clearance, _, _, _, _ = self._evaluate_candidate(obs, target_speed, speed, env)
        return clearance >= 0.0

    def filter_action(self, obs, proposed_action, current_speed, held_target_speed, env=None):
        self.total_checks += 1
        proposed_action = int(proposed_action)
        predicted_speeds = {
            action: self.predicted_target_speed(current_speed, action, held_target_speed)
            for action in range(len(self.target_speeds))
        }
        evaluations = {
            action: self._evaluate_candidate(obs, target, current_speed, env)
            for action, target in predicted_speeds.items()
        }
        p = evaluations[proposed_action]
        self.last_proposed_min_clearance = float(p[0])
        self.last_proposed_min_distance = float(p[1])
        self.last_proposed_closest_vehicle = p[2]
        self.last_proposed_prediction_mode = p[3]
        self.last_proposed_braking_distance = float(p[4])

        if p[0] >= 0.0:
            chosen = proposed_action
            intervened = False
            all_unsafe = False
        else:
            safe_actions = [a for a, result in evaluations.items() if result[0] >= 0.0]
            if safe_actions:
                # Among safe alternatives, choose the lowest target speed.
                #chosen = min(safe_actions, key=lambda a: (predicted_speeds[a], a))
                #all_unsafe = False

                # Among safe alternatives, choose the highest target speed.
                chosen = max(
                    safe_actions,
                    key=lambda a: (predicted_speeds[a], -a)
                )
                all_unsafe = False
            else:
                # No candidate is predicted safe: choose the action with the
                # greatest minimum clearance (least predicted risk), then lower speed.
                chosen = max(
                    evaluations,
                    key=lambda a: (evaluations[a][0], -predicted_speeds[a], -a),
                )
                all_unsafe = True
            intervened = chosen != proposed_action
            if intervened:
                self.interventions += 1

        selected = evaluations[chosen]
        self.last_executed_action = int(chosen)
        self.last_executed_min_clearance = float(selected[0])
        self.last_intervened = bool(intervened)
        self.last_all_actions_unsafe = bool(all_unsafe)
        self.last_prediction_mode = selected[3]
        return int(chosen)
