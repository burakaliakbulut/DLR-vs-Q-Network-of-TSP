import os
import matplotlib.pyplot as plt
from typing import Tuple, List
from environment import TSPEnv
from agent import DQNAgent

def train_agent() -> Tuple[DQNAgent, TSPEnv]:
    num_cities: int = 10         
    episodes: int = 500          
    target_update: int = 10      
    
    env = TSPEnv(num_cities=num_cities)
    agent = DQNAgent(num_cities=num_cities)
    
    episode_rewards: List[float] = []
    
    print("Eğitim Başlıyor...")
    
    for e in range(episodes):
        state = env.reset()
        total_reward: float = 0.0
        done: bool = False
        
        while not done:
            action: int = agent.act(state)
            next_state, reward, done = env.step(action)
            
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            
            state = next_state
            total_reward += reward
            
        episode_rewards.append(total_reward)
        
        if e % target_update == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
            
        if e % 50 == 0:
            print(f"Tur: {e}/{episodes} | Toplam Ödül: {total_reward:.2f} | Epsilon: {agent.epsilon:.2f}")

    print("Eğitim Tamamlandı!")
    
    plt.plot(episode_rewards) # type: ignore
    plt.title('Eğitim Sürecinde Modele Verilen Ödüller (Yakınsama Grafiği)') # type: ignore
    plt.xlabel('Eğitim Turu (Episode)') # type: ignore
    plt.ylabel('Toplam Ödül (Daha yüksek daha iyi)') # type: ignore
    plt.grid(True) # type: ignore
    
    os.makedirs('../results', exist_ok=True)
    plt.savefig('../results/training_reward_plot.png') # type: ignore
    print("Yakınsama grafiği '../results/training_reward_plot.png' olarak kaydedildi.")
    
    return agent, env
    
    return agent, env

if __name__ == "__main__":
    trained_agent, final_env = train_agent()