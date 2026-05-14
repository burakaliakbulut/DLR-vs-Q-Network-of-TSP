import numpy as np
from typing import Dict, List, Set, Any, Tuple

class TSPEnv:
    def __init__(self, num_cities: int = 10) -> None:
        self.num_cities: int = num_cities
        # Şehirlerin (x, y) koordinatlarını 0-1 aralığında rastgele oluşturuyoruz
        self.city_coords: np.ndarray = np.random.rand(num_cities, 2)
        self.reset()

    def reset(self) -> Dict[str, Any]:
        """Her yeni eğitim turunda (episode) çevreyi sıfırlar."""
        self.visited: Set[int] = set()
        self.current_city: int = 0  # Satıcı her zaman 0. şehirden başlasın
        self.visited.add(self.current_city)
        self.path: List[int] = [self.current_city]
        return self._get_state()

    def _get_state(self) -> Dict[str, Any]:
        """Ajanın karar vermesi için o anki durumu (state) döndürür."""
        return {
            "current_city": self.current_city,
            "visited_cities": list(self.visited),
            "coordinates": self.city_coords
        }

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool]:
        """Ajanın seçtiği şehre (aksiyon) gitmesini sağlar ve sonucu döndürür."""
        done: bool = False
        reward: float = 0.0

        if action in self.visited:
            # KURAL İHLALİ: Zaten gidilmiş bir şehre gitmeye çalışırsa ağır ceza ver ve bitir.
            reward = -100.0 
            done = True
        else:
            # İki şehir arasındaki Öklid mesafesini hesapla
            dist: float = float(np.linalg.norm(self.city_coords[self.current_city] - self.city_coords[action]))
            
            reward = -dist
            
            self.current_city = action
            self.visited.add(action)
            self.path.append(action)

        if len(self.visited) == self.num_cities:
            done = True
            final_dist: float = float(np.linalg.norm(self.city_coords[self.current_city] - self.city_coords[self.path[0]]))
            reward -= final_dist

        return self._get_state(), reward, done