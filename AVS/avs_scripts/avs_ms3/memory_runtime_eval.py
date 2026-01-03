import torch
import time
import numpy as np
from typing import List, Dict, Any, Union, Tuple
import psutil
import gc

class ModelBenchmark:
    def __init__(
        self, 
        model_name: str, 
        model: torch.nn.Module, 
        input_shapes: Dict[str, Union[tuple, List[tuple]]], 
        input_types: Dict[str, torch.dtype] = None
    ):
        """
        初始化benchmark类，支持多输入模型
        
        Args:
            model_name: 模型名称
            model: PyTorch模型
            input_shapes: 输入数据形状的字典
                格式: {"input_name": shape_tuple} 或 
                     {"input_name": [shape_tuple1, shape_tuple2]}
                例如: {
                    "image": (3, 224, 224),
                    "text": (512,),
                    "features": [(100,), (200,)]  # 对于需要多个tensor的输入
                }
            input_types: 输入数据类型的字典 (可选)
                格式: {"input_name": torch.dtype}
                默认都使用 torch.float32
        """
        self.model_name = model_name
        self.model = model
        self.input_shapes = input_shapes
        self.input_types = input_types or {k: torch.float32 for k in input_shapes}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _generate_input_data(self, batch_size: int) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        生成模型所需的所有输入数据
        
        Args:
            batch_size: 批次大小
            
        Returns:
            包含所有输入tensor的字典
        """
        inputs = {}
        for name, shape in self.input_shapes.items():
            if isinstance(shape, tuple):
                # 单个tensor的情况
                inputs[name] = torch.randn(
                    (batch_size, *shape), 
                    dtype=self.input_types[name]
                ).to(self.device)
            else:
                # 多个tensor的情况
                inputs[name] = [
                    torch.randn((batch_size, *s), dtype=self.input_types[name]).to(self.device)
                    for s in shape
                ]
        return inputs

    def _clear_inputs(self, inputs: Dict[str, Union[torch.Tensor, List[torch.Tensor]]]):
        """清理输入数据"""
        for tensors in inputs.values():
            if isinstance(tensors, list):
                for t in tensors:
                    del t
            else:
                del tensors

    def measure_memory(self, batch_size: int) -> Dict[str, float]:
        """
        测量模型在给定batch size下的显存占用
        
        Args:
            batch_size: 批次大小
            
        Returns:
            包含显存使用信息的字典
        """
        torch.cuda.empty_cache()
        gc.collect()
        
        # 记录初始显存
        torch.cuda.reset_peak_memory_stats()
        initial_memory = torch.cuda.memory_allocated()
        
        # 生成输入数据
        inputs = self._generate_input_data(batch_size)
        
        # 运行前向传播
        with torch.no_grad():
            _ = self.model(**inputs)
            
        # 计算峰值显存和当前显存
        peak_memory = torch.cuda.max_memory_allocated()
        current_memory = torch.cuda.memory_allocated()
        
        # 清理显存
        self._clear_inputs(inputs)
        torch.cuda.empty_cache()
        gc.collect()
        
        return {
            "peak_memory_mb": (peak_memory - initial_memory) / 1024**2,
            "current_memory_mb": (current_memory - initial_memory) / 1024**2
        }

    def measure_runtime(
        self, 
        batch_size: int, 
        num_iterations: int = 100, 
        warmup: int = 10
    ) -> Dict[str, float]:
        """
        测量模型在给定batch size下的运行时间
        
        Args:
            batch_size: 批次大小
            num_iterations: 测试迭代次数
            warmup: 预热迭代次数
            
        Returns:
            包含运行时间信息的字典
        """
        times = []
        
        # 生成输入数据
        inputs = self._generate_input_data(batch_size)
        
        # 预热
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(**inputs)
        
        # 测量运行时间
        with torch.no_grad():
            for _ in range(num_iterations):
                torch.cuda.synchronize()
                start_time = time.perf_counter()
                
                _ = self.model(**inputs)
                
                torch.cuda.synchronize()
                end_time = time.perf_counter()
                times.append(end_time - start_time)
        
        # 清理
        self._clear_inputs(inputs)
        torch.cuda.empty_cache()
        
        times = np.array(times)
        return {
            "mean_time": np.mean(times),
            "std_time": np.std(times),
            "median_time": np.median(times),
            "per_sample_time": np.mean(times) / batch_size
        }

    def benchmark(self, batch_sizes: List[int]) -> Dict[str, Any]:
        """
        对模型进行全面的性能测试
        
        Args:
            batch_sizes: 要测试的batch size列表
            
        Returns:
            包含所有测试结果的字典
        """
        results = {
            "model_name": self.model_name,
            "input_shapes": self.input_shapes,
            "batch_sizes": {},
        }
        
        for bs in batch_sizes:
            memory_stats = self.measure_memory(bs)
            runtime_stats = self.measure_runtime(bs)
            
            results["batch_sizes"][bs] = {
                "memory": memory_stats,
                "runtime": runtime_stats
            }
            
        return results

def print_benchmark_results(results: Dict[str, Any]):
    """打印benchmark结果"""
    print(f"\nBenchmark Results for {results['model_name']}")
    print("-" * 80)
    print("\nInput Shapes:")
    for name, shape in results['input_shapes'].items():
        print(f"  {name}: {shape}")
    
    for bs, stats in results["batch_sizes"].items():
        print(f"\nBatch Size: {bs}")
        print(f"Memory Usage:")
        print(f"  Peak Memory: {stats['memory']['peak_memory_mb']:.2f} MB")
        print(f"  Current Memory: {stats['memory']['current_memory_mb']:.2f} MB")
        print(f"Runtime Stats:")
        print(f"  Mean Time: {stats['runtime']['mean_time']*1000:.2f} ms")
        print(f"  Time per Sample: {stats['runtime']['per_sample_time']*1000:.2f} ms")
        print(f"  Std Dev: {stats['runtime']['std_time']*1000:.2f} ms")

# 使用示例
if __name__ == "__main__":
    # 创建一个多输入的测试模型
    class MultiInputModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder = torch.nn.Sequential(
                torch.nn.Conv2d(3, 64, 3),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d((1, 1)),
                torch.nn.Flatten()
            )
            self.text_encoder = torch.nn.Linear(512, 64)
            self.classifier = torch.nn.Linear(128, 10)
            
        def forward(self, image, text):
            img_feat = self.image_encoder(image)
            text_feat = self.text_encoder(text)
            combined = torch.cat([img_feat, text_feat], dim=1)
            return self.classifier(combined)
    
    # 定义输入形状
    input_shapes = {
        "image": (3, 224, 224),
        "text": (512,)
    }
    
    # 可选：定义输入类型
    input_types = {
        "image": torch.float32,
        "text": torch.float32
    }
    
    # 初始化benchmark
    model = MultiInputModel()
    benchmark = ModelBenchmark("MultiInputModel", model, input_shapes, input_types)
    
    # 运行测试
    results = benchmark.benchmark([1, 8, 16, 32])
    
    # 打印结果
    print_benchmark_results(results)