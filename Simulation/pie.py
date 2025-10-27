import random
import matplotlib.pyplot as plt


N = 1000000

x_inside = []
y_inside = []
x_outside = []
y_outside = []

count_inside = 0

for _ in range(N):
    x = random.random()
    y = random.random()
    
    if x**2 + y**2 <= 1:
        count_inside += 1
        x_inside.append(x)
        y_inside.append(y)
    else:
        x_outside.append(x)
        y_outside.append(y)


pi_estimate = 4 * count_inside / N
print("Estimated value of π =", pi_estimate)


plt.figure(figsize=(10,7))
plt.scatter(x_inside, y_inside, color='blue', s=1, label='Inside Circle')
plt.scatter(x_outside, y_outside, color='red', s=1, label='Outside Circle')

circle = plt.Circle((0, 0), 1, color='green', fill=False, linewidth=2)
plt.gca().add_artist(circle)

plt.title(f"Monte Carlo Simulation for π\nEstimated π ≈ {pi_estimate:.5f}")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()
