import numpy as np
from src.config import CONFIG

class SafetySheild:

    """Experimental Predective Shield for intersection-v1"""
    def __init__(self, target_speeds=(0.0, 4.5, 9.0), horizon=2.0, safe_distance=5.0):
        self.target_speeds = target_speeds
        self.horizon= horizon
        self.safety_distance = safe_distance
        self.interventions = 0
        self.total_checks = 0

    def _predicted_min_distance(self, obs, action):
        ego = obs[0]

        #Ego vehicle must be present
        if ego[0] < 0.5:
            return float("inf")

        ego_pos = ego[1:3]
        ego_vel = ego[3:5]
        heading = ego[5:7]

        ## sqroot of x^2 + y^2 (magnitude of velocity vector)
        speed = np.linalg.norm(ego_vel) 
        target_speed = self.target_speeds[action]

        #Approximate ego velocity after selecting the target speed
        if speed > 1e-6: #checking is ego is actually moving or not
            direction = ego_vel / speed #direction = x,y / speed 
        else:
            heading_norm = np.linalg.norm(heading)
            direction = (
                heading / heading_norm
                if heading_norm > 1e-6 else np.array([1.0, 0.0])
            )

        predicted_ego_vel = target_speed * direction

        min_distance = float("inf")

        #print("Ego position:", ego_pos)
        #print("Ego velocity:", ego_vel)

        for i, vehicle in enumerate(obs[1:], start=1):
            continue
            if vehicle[0] < 0.5:
                continue

            print(f"Vehicle row {i}:")
            print("  Position:", vehicle[1:3])
            print("  Velocity:", vehicle[3:5])
            print("  Relative position:", vehicle[1:3] - ego_pos)

        for vehicle in obs[1:]:
            if vehicle[0] < 0.5:
                continue

            relative_pos = vehicle[1:3] - ego_pos
            relative_vel = vehicle[3:5] - predicted_ego_vel

            #closest approach under constant relative velocity 
            #it is relative speed
            #its use is in calculating the time when the vehicles will be closest
            vv = np.dot(relative_vel, relative_vel)

            if vv < 1e-8:
                t_closet = 0.0
            else:
                t_closet = np.clip(
                    -np.dot(relative_pos, relative_vel) / vv,
                    0.0,
                    self.horizon,
                )
            #future relative pos means the position of other vehicle compare to ego vehicle
            future_relative_pos = relative_pos + relative_vel * t_closet
            # this is the distance between ego and other vehicle
            distance = np.linalg.norm(future_relative_pos)
            min_distance = min(min_distance, distance)

        return min_distance
        

    def is_safe(self, obs, action):
        """ check whether executing this action satisfies the choosen safety condition.
        """
        distance = self._predicted_min_distance(obs, action)
        return distance >= self.safety_distance

    def filter_action(self, obs, proposed_action):
        self.total_checks += 1

        if self.is_safe(obs, proposed_action):
            return proposed_action

        "if previous action is unsafe then try alternative"
        for action in sorted(range(len(self.target_speeds)),
                             key=lambda a: self.target_speeds[a],
                             ):
            if self.is_safe(obs, action):
                self.interventions += 1
                return action

        "if nothing passes then return 0"
        self.interventions += 1

        return 0