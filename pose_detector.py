# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import numpy as np
import os
import math

# ============================================================================
# 미디어파이프 모델 초기화
# ============================================================================
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

# ============================================================================
# 설정값 (Configuration)
# ============================================================================
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

# 감지 민감도
TONGUE_OUT_THRESHOLD = 0.04
MOUTH_OPEN_THRESHOLD = 0.05
CHIN_TOUCH_THRESHOLD = 0.1
VISIBILITY_THRESHOLD = 0.8 # 팔 전체 인식을 위해 가시성 기준 상향
GIVE_HORIZONTAL_THRESHOLD = 0.1
FACE_PROXIMITY_THRESHOLD = 0.4
ABSOLUTE_MIN_DISTANCE = 0.15
ELBOW_STRAIGHT_ANGLE = 160 # 팔이 펴졌다고 판단하는 최소 각도

# ============================================================================
# 이미지 로드
# ============================================================================
def load_images():
    image_folder = "pngs"
    image_files = {
        "PERO": "icon_PERO.png", "THANKS": "icon_THANKS.png", "NO": "icon_NO.png",
        "GIVE": "icon_GIVE.png", "C": "icon_C.png", "HMM": "icon_HMM.png",
        "NERD": "icon_NERD.png", "ABSOLUTE": "icon_ABSOLUTE.png",
        "DEFAULT": "icon_DEFAULT.png"
    }
    images = {}
    try:
        if not os.path.isdir(image_folder): raise FileNotFoundError(f"[에러] '{image_folder}' 폴더를 찾을 수 없습니다.")
        for key, file_name in image_files.items():
            file_path = os.path.join(image_folder, file_name)
            if not os.path.exists(file_path): raise FileNotFoundError(f"[에러] '{file_path}' 파일을 찾을 수 없습니다.")
            img = cv2.imread(file_path)
            if img is None: raise IOError(f"[에러] '{file_path}' 파일을 불러올 수 없습니다.")
            images[key] = cv2.resize(img, (WINDOW_WIDTH, WINDOW_HEIGHT))
        print("[성공] 모든 아이콘 이미지를 성공적으로 불러왔습니다.")
        return images
    except (FileNotFoundError, IOError) as e:
        print(e); return None

# ============================================================================
# 제스처 감지 헬퍼 함수
# ============================================================================
def get_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def get_angle(a, b, c):
    ang = math.degrees(math.atan2(c.y-b.y, c.x-b.x) - math.atan2(a.y-b.y, a.x-b.x))
    return ang + 360 if ang < 0 else ang

def is_finger_straight(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y < landmarks[pip_id].y

def is_finger_curled(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y > landmarks[pip_id].y

def is_hand_open(hand_landmarks):
    return all(is_finger_straight(hand_landmarks.landmark, tip, pip) for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)])

# ============================================================================
# 제스처 감지 주 함수
# ============================================================================
def is_tongue_out(face_landmarks):
    return abs(face_landmarks.landmark[13].y - face_landmarks.landmark[14].y) > TONGUE_OUT_THRESHOLD

def is_thumbs_up(hand_landmarks):
    try:
        lm = hand_landmarks.landmark
        if lm[4].y < lm[3].y and all(is_finger_curled(lm, tip, pip) for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]):
            return True
    except: pass
    return False

def are_arms_crossed(pose_landmarks):
    try:
        lm = pose_landmarks.landmark
        if all(lm[id].visibility > VISIBILITY_THRESHOLD for id in [11, 12, 15, 16]):
            if (lm[15].x > lm[12].x and lm[16].x < lm[11].x) and (lm[15].y > lm[11].y and lm[16].y > lm[12].y):
                return True
    except: pass
    return False

def is_palm_up(hand_landmarks):
    try:
        lm = hand_landmarks.landmark
        avg_finger_y = np.mean([lm[t].y for t in [8, 12, 16, 20]])
        if abs(avg_finger_y - lm[0].y) < GIVE_HORIZONTAL_THRESHOLD and lm[5].y < lm[0].y and lm[17].y < lm[0].y and is_hand_open(hand_landmarks):
            return True
    except: pass
    return False

def is_pointing_back_soyjack(face_lm, hand_lm, pose_lm, handedness):
    """'Soyjack' 포즈 (C) - 로직 전체 개선"""
    # 1. 입 벌리기 확인
    if not (abs(face_lm.landmark[13].y - face_lm.landmark[14].y) > MOUTH_OPEN_THRESHOLD): return False
    
    try:
        # 2. 손 모양 확인: 검지만 펴고 나머지는 구부림
        is_pointing_hand = is_finger_straight(hand_lm.landmark, 8, 6) and \
                           all(is_finger_curled(hand_lm.landmark, tip, pip) for tip, pip in [(12, 10), (16, 14), (20, 18)])
        if not is_pointing_hand: return False
        
        hand_label = handedness.classification[0].label
        
        # 3. 팔 상태 확인 (Pose 모델)
        if hand_label == 'Right':
            shoulder, elbow, wrist = pose_lm.landmark[12], pose_lm.landmark[14], pose_lm.landmark[16]
        else: # Left
            shoulder, elbow, wrist = pose_lm.landmark[11], pose_lm.landmark[13], pose_lm.landmark[15]
            
        # 3-1. 팔 전체가 화면에 보이는지 확인
        if not (shoulder.visibility > VISIBILITY_THRESHOLD and elbow.visibility > VISIBILITY_THRESHOLD and wrist.visibility > VISIBILITY_THRESHOLD):
            return False
            
        # 3-2. 팔이 곧게 펴져 있는지 확인
        elbow_angle = get_angle(shoulder, elbow, wrist)
        if elbow_angle > ELBOW_STRAIGHT_ANGLE:
             # 3-3. 뒤를 가리키는지 확인 (손목이 어깨보다 옆으로 멀리 떨어져 있음)
             if wrist.x > shoulder.x + 0.1 or wrist.x < shoulder.x - 0.1 :
                return True

    except: pass
    return False

def is_chin_touch(face_lm, hand_lm):
    try:
        angle = get_angle(hand_lm.landmark[8], hand_lm.landmark[4], hand_lm.landmark[2])
        if 60 < angle < 130 and get_distance(face_lm.landmark[152], hand_lm.landmark[4]) < CHIN_TOUCH_THRESHOLD:
            return True
    except: pass
    return False

def is_nerd_pose(face_lm, hand_lm, handedness):
    try:
        if get_distance(hand_lm.landmark[0], face_lm.landmark[1]) < FACE_PROXIMITY_THRESHOLD:
            hand_label = handedness.classification[0].label
            is_same_side = (hand_label == "Left" and hand_lm.landmark[0].x < face_lm.landmark[1].x) or \
                           (hand_label == "Right" and hand_lm.landmark[0].x > face_lm.landmark[1].x)
            if is_same_side and is_finger_straight(hand_lm.landmark, 8, 6) and \
               all(is_finger_curled(hand_lm.landmark, tip, pip) for tip, pip in [(12, 10), (16, 14), (20, 18)]):
                return True
    except: pass
    return False

def is_absolute_pose(face_lm, hands_lm):
    try:
        if len(hands_lm) == 2 and is_hand_open(hands_lm[0]) and is_hand_open(hands_lm[1]):
            dist1 = get_distance(face_lm.landmark[152], hands_lm[0].landmark[0])
            dist2 = get_distance(face_lm.landmark[152], hands_lm[1].landmark[0])
            if (ABSOLUTE_MIN_DISTANCE < dist1 < FACE_PROXIMITY_THRESHOLD) and \
               (ABSOLUTE_MIN_DISTANCE < dist2 < FACE_PROXIMITY_THRESHOLD):
                if hands_lm[0].landmark[0].y > hands_lm[0].landmark[5].y and hands_lm[1].landmark[0].y > hands_lm[1].landmark[5].y:
                    return True
    except: pass
    return False

# ============================================================================
# 메인 함수
# ============================================================================
def main():
    images = load_images()
    if images is None: return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("[에러] 웹캠을 열 수 없습니다."); return

    cv2.namedWindow('Webcam Feed', cv2.WINDOW_NORMAL); cv2.namedWindow('Icon Output', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Webcam Feed', WINDOW_WIDTH, WINDOW_HEIGHT); cv2.resizeWindow('Icon Output', WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.moveWindow('Webcam Feed', 100, 100); cv2.moveWindow('Icon Output', WINDOW_WIDTH + 150, 100)
    
    with mp_pose.Pose() as pose, mp_face_mesh.FaceMesh(refine_landmarks=True) as face_mesh, mp_hands.Hands(max_num_hands=2) as hands:
        while cap.isOpened():
            success, frame = cap.read()
            if not success: continue

            frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1)
            frame.flags.writeable = False
            pose_results, face_results, hands_results = pose.process(frame), face_mesh.process(frame), hands.process(frame)
            frame.flags.writeable = True
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            current_state = "DEFAULT"
            num_hands = len(hands_results.multi_hand_landmarks) if hands_results.multi_hand_landmarks else 0

            # --- 제스처 우선순위 판별 ---
            if pose_results.pose_landmarks and are_arms_crossed(pose_results.pose_landmarks):
                current_state = "NO"
            elif num_hands == 2 and face_results.multi_face_landmarks:
                if is_absolute_pose(face_results.multi_face_landmarks[0], hands_results.multi_hand_landmarks):
                    current_state = "ABSOLUTE"
            elif num_hands == 1 and face_results.multi_face_landmarks and pose_results.pose_landmarks:
                face_lm = face_results.multi_face_landmarks[0]
                hand_lm = hands_results.multi_hand_landmarks[0]
                handedness = hands_results.multi_handedness[0]
                
                # Soyjack 포즈는 다른 한 손 제스처보다 복잡하므로 우선순위를 높임
                if is_pointing_back_soyjack(face_lm, hand_lm, pose_results, handedness): current_state = "C"
                elif is_chin_touch(face_lm, hand_lm): current_state = "HMM"
                elif is_nerd_pose(face_lm, hand_lm, handedness): current_state = "NERD"
                elif is_thumbs_up(hand_lm): current_state = "THANKS"
                elif is_palm_up(hand_lm): current_state = "GIVE"

            if current_state == "DEFAULT" and face_results.multi_face_landmarks:
                 if is_tongue_out(face_results.multi_face_landmarks[0]): current_state = "PERO"

            status_text = f"STATE: {current_state}"
            cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.imshow('Webcam Feed', frame); cv2.imshow('Icon Output', images[current_state])
            if cv2.waitKey(5) & 0xFF == ord('q'): break
            
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()