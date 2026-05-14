import numpy as np
from typing import List, Tuple, Set, Optional

class GreedyTSP:
    def __init__(self, city_coords: np.ndarray) -> None:
        self.city_coords: np.ndarray = city_coords
        self.num_cities: int = len(city_coords)

    def solve(self, start_city: int = 0) -> Tuple[List[int], float]:
        """Açgözlü yaklaşımla (En Yakın Komşu) rotayı hesaplar."""
        unvisited: Set[int] = set(range(self.num_cities))
        path: List[int] = [start_city]
        unvisited.remove(start_city)
        
        current_city: int = start_city
        total_distance: float = 0.0
        
        while unvisited:
            nearest_city: Optional[int] = None
            min_dist: float = float('inf')
            
            for city in unvisited:
                dist: float = float(np.linalg.norm(self.city_coords[current_city] - self.city_coords[city]))
                if dist < min_dist:
                    min_dist = dist
                    nearest_city = city
            
            if nearest_city is not None:
                path.append(nearest_city)
                unvisited.remove(nearest_city)
                total_distance += min_dist
                current_city = nearest_city
            
        return_dist: float = float(np.linalg.norm(self.city_coords[current_city] - self.city_coords[start_city]))
        total_distance += return_dist
        path.append(start_city)
        
        return path, total_distance