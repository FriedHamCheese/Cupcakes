from typing import Callable, Any

embedding_dimensions = 512
embedding_columns = [f'embedding_{index}' for index in range(embedding_dimensions)]

def clamp(value, lower, upper):
  return max(lower, min(value, upper))