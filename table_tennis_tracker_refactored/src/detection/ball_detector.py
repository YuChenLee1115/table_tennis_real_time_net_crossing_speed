"""
球體偵測器
從運動遮罩中識別和篩選球體候選
使用多重評分機制和軌跡預測提高準確性
"""

import cv2
import numpy as np
import math
from typing import List, Optional, Tuple, Dict, Any
from collections import deque
from dataclasses import dataclass
from ..core.config import DetectionConfig
from ..core.events import BallDetectionEvent, BallPosition


@dataclass
class BallCandidate:
    """球體候選物件 - 包含完整的評估資訊"""
    position_roi: Tuple[int, int]  # ROI座標系中的位置
    area: float                    # 輪廓面積
    circularity: float             # 圓度評分 (0-1)
    contour: Optional[np.ndarray]  # 原始輪廓資料
    score: float = 0.0             # 綜合評分
    
    # 額外的形狀特徵
    aspect_ratio: float = 1.0                # 長寬比
    solidity: float = 1.0                    # 實心度 (凸包面積比)
    extent: float = 1.0                      # 填充度 (邊界框面積比)


class BallDetector:
    """改進的球體偵測器 - 使用多重評分機制和軌跡預測
    
    主要改進:
    - 多維度特徵評估 (面積、圓度、實心度、軌跡一致性)
    - 以最近的軌跡點預測位置，優先選擇在軌跡上的候選
    """
    
    def __init__(self, config: DetectionConfig, roi_start_x: int, roi_top_y: int, frame_width: int):
        self.config = config
        self.roi_start_x = roi_start_x
        self.roi_top_y = roi_top_y
        self.frame_width = frame_width
        
        # 軌跡管理 - 存儲更多歷史點以改善預測
        self.trajectory = deque(maxlen=config.max_trajectory_points)
        
        # 候選評分權重
        self.score_weights = {
            'circularity': 0.25,     # 圓度權重
            'size_consistency': 0.25, # 大小一致性權重  
            'trajectory': 0.30,      # 軌跡一致性權重
            'shape_features': 0.20   # 其他形狀特徵權重
        }
        
        # 檢測品質統計
        self.detection_stats = {
            'successful_detections': 0,
            'total_attempts': 0,
            'average_candidates': 0
        }
        
        self.min_trajectory_points_for_prediction = 3
        
    def detect_from_motion_mask(self, motion_mask: np.ndarray, 
                               current_timestamp: float) -> Optional[BallDetectionEvent]:
        """從運動遮罩中偵測球體 - 改進版本使用多重評分機制
        
        這是球體檢測的主函數，整合了輪廓分析、特徵評估、軌跡預測等多種技術：
        
        處理流程：
        1. 輪廓檢測：在運動遮罩中尋找所有可能的球體候選
        2. 特徵分析：計算每個候選的面積、圓度、實心度等幾何特徵
        3. 多重評分：基於形狀特徵、軌跡一致性、大小一致性等進行綜合評分
        4. 軌跡更新：更新球體軌跡歷史和統計資訊
        
        評分機制：
        - 圓度評分（25%）：越接近圓形分數越高
        - 大小一致性（25%）：與歷史大小的一致性
        - 軌跡一致性（30%）：與預測軌跡的符合程度  
        - 形狀特徵（20%）：長寬比、實心度、填充度的綜合評估
        
        Args:
            motion_mask (np.ndarray): 運動物體的二值化遮罩（255為運動區域）
            current_timestamp (float): 當前時間戳（秒）
            
        Returns:
            Optional[BallDetectionEvent]: 球體檢測事件，包含：
                - position: 球體位置（ROI和全局座標）
                - area: 球體面積
                - circularity: 圓度評分
                - contour: 原始輪廓資料
                若沒有檢測到有效球體則返回None
                
        性能特點：
            - 實時多候選評估和比較
        """
        self.detection_stats['total_attempts'] += 1
        
        # 尋找候選輪廓
        candidates = self._find_candidates(motion_mask)
        self.detection_stats['average_candidates'] = len(candidates)
        
        if not candidates:
            return None
        
        # 評估和選擇最佳候選
        best_candidate = self._select_best_candidate(candidates, current_timestamp)
        if not best_candidate:
            return None
        
        # 建立球體位置物件
        ball_position = self._create_ball_position(best_candidate, current_timestamp)
        
        # 更新軌跡和統計
        self._update_trajectory(ball_position, best_candidate.area)
        self.detection_stats['successful_detections'] += 1
        
        # 創建檢測事件
        detection_event = BallDetectionEvent(
            position=ball_position,
            area=best_candidate.area,
            circularity=best_candidate.circularity,
            contour=best_candidate.contour
        )
        
        return detection_event
    
    def _find_candidates(self, motion_mask: np.ndarray) -> List[BallCandidate]:
        """尋找球體候選 - 使用改進的輪廓分析"""
        contours, _ = cv2.findContours(
            motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        candidates = []
        for contour in contours:
            candidate = self._analyze_contour(contour)
            if candidate and self._is_valid_candidate(candidate):
                candidates.append(candidate)
        
        return candidates
    
    def _analyze_contour(self, contour: np.ndarray) -> Optional[BallCandidate]:
        """分析單個輪廓並創建候選 - 包含更多形狀特徵"""
        area = cv2.contourArea(contour)
        
        # 基本面積檢查
        if area < self.config.min_ball_area_px or area > self.config.max_ball_area_px:
            return None
        
        # 計算輪廓的各種幾何特徵
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return None
        
        # 圓度計算
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # 獲取中心點
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return None
        
        center_x = int(moments['m10'] / moments['m00'])
        center_y = int(moments['m01'] / moments['m00'])
        
        # 計算其他形狀特徵
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # 邊界框特徵
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 1.0
        extent = area / (w * h) if (w * h) > 0 else 0
        
        return BallCandidate(
            position_roi=(center_x, center_y),
            area=area,
            circularity=circularity,
            contour=contour,
            aspect_ratio=aspect_ratio,
            solidity=solidity,
            extent=extent
        )
    
    def _is_valid_candidate(self, candidate: BallCandidate) -> bool:
        """檢查候選是否符合球體的基本特徵"""
        # 圓度檢查
        if candidate.circularity < self.config.min_ball_circularity:
            return False
        
        # 實心度檢查 - 球應該相當實心
        if candidate.solidity < 0.7:
            return False
        
        return True
    
    def _select_best_candidate(self, candidates: List[BallCandidate], 
                              current_timestamp: float) -> Optional[BallCandidate]:
        """選擇最佳候選 - 使用多重評分機制"""
        if not candidates:
            return None
        
        # 計算每個候選的綜合評分
        for candidate in candidates:
            candidate.score = self._calculate_candidate_score(candidate, current_timestamp)
        
        # 選擇評分最高的候選
        best_candidate = max(candidates, key=lambda c: c.score)
        
        # 確保評分超過最低閾值
        min_score_threshold = 0.3
        if best_candidate.score < min_score_threshold:
            return None
        
        return best_candidate
    
    def _calculate_candidate_score(self, candidate: BallCandidate, 
                                  current_timestamp: float) -> float:
        """計算候選的綜合評分 - 考慮多個因素"""
        scores = {}
        
        # 1. 圓度評分 (0-1)
        scores['circularity'] = min(1.0, candidate.circularity / 1.0)
        
        # 2. 大小一致性評分
        scores['size_consistency'] = self._calculate_size_consistency_score(candidate.area)
        
        # 3. 軌跡一致性評分（軌跡使用全局座標）
        roi_x, roi_y = candidate.position_roi
        scores['trajectory'] = self._calculate_trajectory_consistency_score(
            (roi_x + self.roi_start_x, roi_y + self.roi_top_y), current_timestamp
        )
        
        # 4. 形狀特徵綜合評分
        scores['shape_features'] = self._calculate_shape_features_score(candidate)
        
        # 加權平均
        total_score = sum(
            scores[key] * self.score_weights[key] 
            for key in scores.keys()
        )
        
        return total_score
    
    def _calculate_size_consistency_score(self, area: float) -> float:
        """計算大小一致性評分 - 基於歷史面積"""
        if len(self.trajectory) < 2:
            return 0.7  # 沒有歷史資料時給予中等分數
        
        # 獲取最近幾次檢測的平均面積
        recent_areas = []
        for _, _, _, metadata in list(self.trajectory)[-5:]:
            if 'area' in metadata:
                recent_areas.append(metadata['area'])
        
        if not recent_areas:
            return 0.7
        
        avg_area = np.mean(recent_areas)
        area_diff_ratio = abs(area - avg_area) / avg_area
        
        # 面積變化越小評分越高
        return max(0.0, 1.0 - area_diff_ratio * 2)
    
    def _calculate_trajectory_consistency_score(self, position: Tuple[int, int], 
                                               current_timestamp: float) -> float:
        """計算軌跡一致性評分 - 基於運動預測"""
        if len(self.trajectory) < self.min_trajectory_points_for_prediction:
            return 0.5  # 軌跡點不足時給予中等分數
        
        # 預測下一個位置
        predicted_pos = self._predict_next_position(current_timestamp)
        if predicted_pos is None:
            return 0.5
        
        # 計算預測誤差
        prediction_error = math.hypot(
            position[0] - predicted_pos[0],
            position[1] - predicted_pos[1]
        )
        
        # 根據預測誤差計算評分
        max_acceptable_error = 50  # 像素
        score = max(0.0, 1.0 - prediction_error / max_acceptable_error)
        
        return score
    
    def _calculate_shape_features_score(self, candidate: BallCandidate) -> float:
        """計算形狀特徵綜合評分"""
        # 長寬比評分 - 越接近1.0越好
        aspect_score = 1.0 - abs(candidate.aspect_ratio - 1.0)
        
        # 實心度評分
        solidity_score = candidate.solidity
        
        # 填充度評分
        extent_score = candidate.extent
        
        # 綜合評分
        return (aspect_score + solidity_score + extent_score) / 3.0
    
    def _predict_next_position(self, current_timestamp: float) -> Optional[Tuple[float, float]]:
        """基於軌跡預測下一個位置"""
        # 使用最近的幾個點進行線性外推
        recent_points = list(self.trajectory)[-3:]
        
        # 計算平均速度向量
        velocities = []
        for i in range(1, len(recent_points)):
            p1_x, p1_y, t1, _ = recent_points[i-1]
            p2_x, p2_y, t2, _ = recent_points[i]
            
            dt = t2 - t1
            if dt > 0:
                vx = (p2_x - p1_x) / dt
                vy = (p2_y - p1_y) / dt
                velocities.append((vx, vy))
        
        if not velocities:
            return None
        
        # 平均速度
        avg_vx = np.mean([v[0] for v in velocities])
        avg_vy = np.mean([v[1] for v in velocities])
        
        # 預測位置
        last_x, last_y, last_t, _ = recent_points[-1]
        dt_prediction = current_timestamp - last_t
        
        predicted_x = last_x + avg_vx * dt_prediction
        predicted_y = last_y + avg_vy * dt_prediction
        
        return (predicted_x, predicted_y)
    
    def _create_ball_position(self, candidate: BallCandidate, 
                             timestamp: float) -> BallPosition:
        """創建球體位置物件"""
        roi_x, roi_y = candidate.position_roi
        
        # 轉換為全局坐標
        global_x = roi_x + self.roi_start_x
        global_y = roi_y + self.roi_top_y
        
        return BallPosition(
            x_global=global_x,
            y_global=global_y,
            x_roi=roi_x,
            y_roi=roi_y,
            timestamp=timestamp
        )
    
    def _update_trajectory(self, ball_position: BallPosition, area: float):
        """將選中的候選加入軌跡"""
        metadata = {'area': area}
        trajectory_point = (
            ball_position.x_global, ball_position.y_global, 
            ball_position.timestamp, metadata
        )
        self.trajectory.append(trajectory_point)
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """獲取檢測統計資訊"""
        success_rate = (
            self.detection_stats['successful_detections'] / 
            max(1, self.detection_stats['total_attempts'])
        )
        
        return {
            'success_rate': success_rate,
            'total_detections': self.detection_stats['successful_detections'],
            'average_candidates': self.detection_stats['average_candidates'],
            'trajectory_length': len(self.trajectory)
        }
    
    def reset(self):
        """重置檢測器狀態"""
        self.trajectory.clear()
        
        # 重置統計
        self.detection_stats = {
            'successful_detections': 0,
            'total_attempts': 0,
            'average_candidates': 0
        }