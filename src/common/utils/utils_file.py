from pathlib import Path


class FileUtils:
    @staticmethod
    def get_file_path_by_hash(data_hash: str) -> Path:
        """根据数据哈希获取文件路径（旧 BinaryData 表已移除）。"""
        raise FileNotFoundError(f"未找到哈希值为 {data_hash} 的数据文件记录")
