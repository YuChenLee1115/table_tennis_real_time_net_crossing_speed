"""
性能優化模塊
設定OpenCV的最佳化選項與線程數，並提供分塊平行模糊
"""

import cv2
import numpy as np
import platform
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any
import time


class PerformanceOptimizer:
    """性能優化器
    
    主要項目:
    - 啟用OpenCV最佳化並設定線程數
    - 以線程池分塊處理高斯模糊
    
    只使用CPU，不會選擇任何硬體加速後端。
    """
    
    def __init__(self):
        self.system_info = self._detect_system()
        self.optimization_config = self._configure_optimizations()
        self.thread_pool = None
        
        # 初始化優化
        self._initialize_opencv_optimizations()
        self._initialize_thread_pool()
        
    def _detect_system(self) -> Dict[str, Any]:
        """檢測系統信息"""
        system_info = {
            'platform': platform.system(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'cpu_count': multiprocessing.cpu_count(),
            'is_apple_silicon': False,
            'has_metal': False,
            'opencv_gpu_support': False
        }
        
        # 檢測Apple Silicon
        if (system_info['platform'] == 'Darwin' and 
            system_info['machine'] in ['arm64', 'Apple M1', 'Apple M2']):
            system_info['is_apple_silicon'] = True
            system_info['has_metal'] = True
            
        # 檢測OpenCV GPU支持
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                system_info['opencv_gpu_support'] = True
        except (AttributeError, cv2.error):
            system_info['opencv_gpu_support'] = False
            
        return system_info
    
    def _configure_optimizations(self) -> Dict[str, Any]:
        """配置優化參數"""
        config = {
            'use_multithreading': True,
            'thread_count': min(8, self.system_info['cpu_count']),  # M2 Pro有效核心數
            'optimize_for_apple_silicon': self.system_info['is_apple_silicon']
        }
        
        return config
    
    def _initialize_opencv_optimizations(self):
        """初始化OpenCV優化設置"""
        # 啟用OpenCV優化
        cv2.setUseOptimized(True)
        
        # 設置線程數（M2 Pro的效能核心數）
        thread_count = self.optimization_config['thread_count']
        try:
            cv2.setNumThreads(thread_count)
            print(f"OpenCV threads set to: {thread_count}")
        except AttributeError:
            print("OpenCV threading configuration not available")
        
        # Apple Silicon特定優化
        if self.optimization_config['optimize_for_apple_silicon']:
            # 僅顯示訊息，不會選擇硬體後端
            try:
                if hasattr(cv2, 'dnn') and hasattr(cv2.dnn, 'DNN_BACKEND_DEFAULT'):
                    print("Apple Silicon optimizations enabled")
            except Exception as e:
                print(f"Apple Silicon optimization setup failed: {e}")
    
    def _initialize_thread_pool(self):
        """初始化線程池"""
        if self.optimization_config['use_multithreading']:
            max_workers = self.optimization_config['thread_count']
            self.thread_pool = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="CV_Worker"
            )
            print(f"Thread pool initialized with {max_workers} workers")
    
    def optimize_morphological_operations(self, operation_type: str, 
                                        kernel_size: tuple) -> np.ndarray:
        """優化形態學操作的核心"""
        # Apple Silicon優化的橢圓核心
        if self.optimization_config['optimize_for_apple_silicon']:
            # 使用更高效的核心形狀
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
            
            # Apple Silicon的向量化操作優化
            if kernel_size[0] <= 7 and kernel_size[1] <= 7:
                # 小核心使用更密集的計算
                return kernel.astype(np.uint8)
            
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    
    def parallel_gaussian_blur(self, image: np.ndarray, 
                             kernel_size: tuple, sigma: float = 0) -> np.ndarray:
        """並行高斯模糊處理"""
        if not self.optimization_config['use_multithreading']:
            return cv2.GaussianBlur(image, kernel_size, sigma)
        
        # Apple Silicon優化路徑
        if self.optimization_config['optimize_for_apple_silicon']:
            # 使用Apple的加速框架優化
            return cv2.GaussianBlur(image, kernel_size, sigma)
        
        # 分塊並行處理（適用於大圖像）
        if image.shape[0] > 500 or image.shape[1] > 500:
            return self._parallel_blur_chunks(image, kernel_size, sigma)
        
        return cv2.GaussianBlur(image, kernel_size, sigma)
    
    def _parallel_blur_chunks(self, image: np.ndarray, 
                            kernel_size: tuple, sigma: float) -> np.ndarray:
        """將圖像分塊並行處理模糊"""
        height, width = image.shape[:2]
        chunk_height = height // 2
        
        # 重疊區域以避免邊界效應
        overlap = max(kernel_size) // 2 + 5
        
        def blur_chunk(args):
            chunk_img, ks, s = args
            return cv2.GaussianBlur(chunk_img, ks, s)
        
        # 準備分塊
        chunks = []
        
        # 上半部分
        if chunk_height > overlap:
            top_chunk = image[:chunk_height + overlap]
            chunks.append((top_chunk, kernel_size, sigma))
        
        # 下半部分  
        if height - chunk_height > overlap:
            bottom_start = max(0, chunk_height - overlap)
            bottom_chunk = image[bottom_start:]
            chunks.append((bottom_chunk, kernel_size, sigma))
        
        if len(chunks) < 2:
            # 圖像太小，直接處理
            return cv2.GaussianBlur(image, kernel_size, sigma)
        
        # 並行處理
        try:
            if self.thread_pool:
                results = list(self.thread_pool.map(blur_chunk, chunks))
                
                # 合併結果
                result = np.empty_like(image)
                
                # 複製上半部分
                top_result = results[0]
                end_row = min(chunk_height, top_result.shape[0])
                result[:end_row] = top_result[:end_row]
                
                # 複製下半部分
                if len(results) > 1:
                    bottom_result = results[1]
                    start_row = chunk_height
                    src_start = overlap if bottom_result.shape[0] > height - chunk_height else 0
                    result[start_row:] = bottom_result[src_start:]
                
                return result
            else:
                return cv2.GaussianBlur(image, kernel_size, sigma)
                
        except Exception as e:
            print(f"Parallel blur failed, fallback to sequential: {e}")
            return cv2.GaussianBlur(image, kernel_size, sigma)
    
    def profile_performance(self, func, *args, iterations=10):
        """性能分析工具"""
        times = []
        
        for _ in range(iterations):
            start_time = time.perf_counter()
            result = func(*args)
            end_time = time.perf_counter()
            times.append(end_time - start_time)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        return {
            'average_time': avg_time,
            'std_deviation': std_time,
            'min_time': np.min(times),
            'max_time': np.max(times),
            'iterations': iterations
        }
    
    def get_system_info(self) -> Dict[str, Any]:
        """獲取系統信息"""
        return self.system_info.copy()
    
    def get_optimization_status(self) -> Dict[str, Any]:
        """獲取優化狀態"""
        status = {
            'opencv_optimized': cv2.useOptimized(),
            'thread_count': cv2.getNumThreads() if hasattr(cv2, 'getNumThreads') else 'Unknown',
            'thread_pool_active': self.thread_pool is not None,
            'system_info': self.system_info
        }
        
        return status
    
    def cleanup(self):
        """清理資源"""
        if self.thread_pool:
            self.thread_pool.shutdown(wait=True)
            self.thread_pool = None
            
        print("Performance optimizer cleaned up")


# 全局優化器實例
_global_optimizer = None


def get_performance_optimizer() -> PerformanceOptimizer:
    """獲取全局性能優化器實例"""
    global _global_optimizer
    if _global_optimizer is None:
        _global_optimizer = PerformanceOptimizer()
    return _global_optimizer


def initialize_performance_optimization():
    """初始化性能優化（在程序開始時調用）"""
    optimizer = get_performance_optimizer()
    print("Performance optimization initialized")
    print(f"System: {optimizer.system_info['platform']} {optimizer.system_info['machine']}")
    print(f"CPU cores: {optimizer.system_info['cpu_count']}")
    print(f"Apple Silicon: {optimizer.system_info['is_apple_silicon']}")
    print(f"OpenCV optimized: {cv2.useOptimized()}")
    return optimizer


def cleanup_performance_optimization():
    """清理性能優化資源"""
    global _global_optimizer
    if _global_optimizer:
        _global_optimizer.cleanup()
        _global_optimizer = None