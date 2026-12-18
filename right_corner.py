
from gym_duckietown.tasks.task_solution import TaskSolution
import cv2
import math

class RightCornerTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)
  
    def normalise_angle(self,ang):
        return (ang + math.pi) % (2 * math.pi) - math.pi
    
    def calculate_dist(self,a,b):
        return math.hypot(a[0]-b[0],a[-1]-b[-1])

    def decode_landmark(self,obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, rejected = detector.detectMarkers(gray)
        if corners is not None and len(corners)>0:
            pts = corners[0][0]
            return (int(pts[:, 0].mean()), int(pts[:, 1].mean()))
        else:
            return None
        
    def solve(self):
        env = self.generated_task['env']
        target_coordinates = self.generated_task['target_coordinates'][-1]
        linear_velocity = 0.3
        angular_velocity = 0
        state = "forward"
        while True:
            obs, _, _, _ = env.step([linear_velocity, angular_velocity])
            env.render()
            if state == "forward":
                if self.decode_landmark(obs) is None:
                    pos_buff = env.cur_pos
                    state = "forward2"
            elif state == "forward2":
                if self.calculate_dist(env.cur_pos,pos_buff)>0.2:
                    state = "turn_right"
                    linear_velocity = 0
                    ang_target = env.cur_angle-math.pi/2
            elif state == "turn_right":
                ang_mismatch = self.normalise_angle(ang_target-env.cur_angle)
                if abs(ang_mismatch) <0.01:
                    state = "forward3"
                    linear_velocity = 0.3
                    angular_velocity = 0
                else:
                    angular_velocity = 10*ang_mismatch/math.pi
            elif state == "forward3":
                print(env.cur_pos,target_coordinates)
                if self.calculate_dist(env.cur_pos,target_coordinates)<0.1:
                    break

