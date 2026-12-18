from gym_duckietown.tasks.task_solution import TaskSolution
import math

class RoundtripTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)

    def normalise_angle(self,ang):
        return (ang + math.pi) % (2 * math.pi) - math.pi
    
    def calculate_dist(self,a,b):
        return math.hypot(a[0]-b[0],a[-1]-b[-1])

    def calculate_ang_to_target(self,a,b):
        return math.atan2(-b[-1]+a[-1],b[0]-a[0])
    
    def solve(self):
        env = self.generated_task["env"]
        target_coordinates = self.generated_task.get("target_coordinates")[-1]
        linear_velocity = 0
        angular_velocity = 0
        start_pos = env.cur_pos
        visited = False
        while True:
            dist = self.calculate_dist(env.cur_pos,target_coordinates)
            ang_to_target =self.calculate_ang_to_target(env.cur_pos,target_coordinates)
            ang_mismatch = self.normalise_angle(ang_to_target-env.cur_angle)
            angular_velocity = 10*ang_mismatch/math.pi
            linear_velocity = 1 if abs(ang_mismatch)<0.01 else 0
            if dist<0.1:
                if visited:
                    break
                else:
                    visited=True
                    target_coordinates = start_pos
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()