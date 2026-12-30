import numpy as np


POSE_LANDMARKS = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

#kiszámolja a b-pontnál lévő szöget
def joint_angle_calculation(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)

    u = a-b
    v = c-b

    if (np.linalg.norm(v) * np.linalg.norm(u)) == 0:
        return 0.0
    
    cosine_angle = np.dot(u, v) / (np.linalg.norm(v) * np.linalg.norm(u))

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    inverse_cosine_angle = np.arccos(cosine_angle)

    return np.degrees(inverse_cosine_angle)


#dictionary, ahol az izületekhez tartozó 3 Mediapose Landmark van kulcs-érték párokba rendezve
JOINT_TRIPLETS = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_shoulder": (23, 11, 13),
    "right_shoulder": (24, 12, 14),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
}

#adott landmarkbol kinyerjük az xyz koordinátákat
def landmark_to_xyz(landmark):
    return [landmark.x, landmark.y, landmark.z]

#angles{} dictionarybe belehelyezzük az adott izülethez tartozó szöget
def extract_angles(landmarks):
    angles = {}
    for joint_name, (a_idx, b_idx, c_idx) in JOINT_TRIPLETS.items():
        #adott izületekhez tartozó xyz koordinátákat bontjuk ki
        a = landmark_to_xyz(landmarks[a_idx])
        b = landmark_to_xyz(landmarks[b_idx])
        c = landmark_to_xyz(landmarks[c_idx])
        angles[joint_name] = joint_angle_calculation(a, b, c)
    return angles

    




