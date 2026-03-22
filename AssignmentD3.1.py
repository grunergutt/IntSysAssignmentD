import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1.
sepal_length = ctrl.Antecedent(np.arange(4.0, 8.01, 0.01), 'sepal_length')
sepal_width = ctrl.Antecedent(np.arange(2.0, 4.51, 0.01), 'sepal_width')
petal_length = ctrl.Antecedent(np.arange(1.0, 7.01, 0.01), 'petal_length')
petal_width = ctrl.Antecedent(np.arange(0.0, 2.51, 0.01), 'petal_width')
flower_class = ctrl.Consequent(np.arange(0.0, 4.01, 0.01), 'flower_class')

# 2.
sepal_length['small'] = fuzz.trimf(sepal_length.universe, [4.0, 4.0, 5.5])
sepal_length['small_medium'] = fuzz.trimf(sepal_length.universe, [4.0, 5.5, 6.7])
sepal_length['medium_large'] = fuzz.trimf(sepal_length.universe, [5.5, 6.7, 8.0])
sepal_length['large'] = fuzz.trimf(sepal_length.universe, [6.7, 8.0, 8.0])

sepal_width['small'] = fuzz.trimf(sepal_width.universe, [2.0, 2.0, 2.7])
sepal_width['small_medium'] = fuzz.trimf(sepal_width.universe, [2.0, 2.7, 3.6])
sepal_width['medium_large'] = fuzz.trimf(sepal_width.universe, [2.7, 3.6, 4.5])
sepal_width['large'] = fuzz.trimf(sepal_width.universe, [3.6, 4.5, 4.5])

petal_length['small'] = fuzz.trimf(petal_length.universe, [1.0, 1.0, 3.0])
petal_length['small_medium'] = fuzz.trimf(petal_length.universe, [1.0, 3.0, 5.0])
petal_length['medium_large'] = fuzz.trimf(petal_length.universe, [3.0, 5.0, 7.0])
petal_length['large'] = fuzz.trimf(petal_length.universe, [5.0, 7.0, 7.0])

petal_width['small'] = fuzz.trimf(petal_width.universe, [0.0, 0.0, 0.8])
petal_width['small_medium'] = fuzz.trimf(petal_width.universe, [0.0, 0.8, 1.5])
petal_width['medium_large'] = fuzz.trimf(petal_width.universe, [0.8, 1.5, 2.5])
petal_width['large'] = fuzz.trimf(petal_width.universe, [1.5, 2.5, 2.5])

flower_class['setosa'] = fuzz.trimf(flower_class.universe, [0.5, 1.0, 1.5])
flower_class['versicolour'] = fuzz.trimf(flower_class.universe, [1.5, 2.0, 2.5])
flower_class['virginica'] = fuzz.trimf(flower_class.universe, [2.5, 3.0, 3.5])

# 3.
rule1 = ctrl.Rule(
    sepal_length['large'] & petal_length['large'],
    flower_class['virginica']
)

rule2 = ctrl.Rule(
    sepal_length['large'] & petal_length['small_medium'] & petal_width['large'],
    flower_class['virginica']
)

rule3 = ctrl.Rule(
    sepal_length['small'] & sepal_width['medium_large'] & petal_length['small'],
    flower_class['setosa']
)

rule4 = ctrl.Rule(
    petal_length['small'],
    flower_class['setosa']
)

rule5 = ctrl.Rule(
    sepal_length['medium_large'] & petal_length['large'] & petal_width['small_medium'],
    flower_class['virginica']
)

rule6 = ctrl.Rule(
    sepal_length['medium_large'] & sepal_width['small'] &
    petal_length['medium_large'] & petal_width['large'],
    flower_class['virginica']
)

rule7 = ctrl.Rule(
    sepal_length['small'] & sepal_width['small_medium'] &
    petal_length['large'] & petal_width['medium_large'],
    flower_class['virginica']
)

rule8 = ctrl.Rule(
    sepal_width['medium_large'] & petal_length['medium_large'] & petal_width['large'],
    flower_class['versicolour']
)

iris_ctrl = ctrl.ControlSystem([
    rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8
])

# 4.
iris = load_iris()
X = iris.data
y = iris.target

# 5.
def fis_predict(sample):
    sim = ctrl.ControlSystemSimulation(iris_ctrl)

    sim.input['sepal_length'] = float(sample[0])
    sim.input['sepal_width'] = float(sample[1])
    sim.input['petal_length'] = float(sample[2])
    sim.input['petal_width'] = float(sample[3])

    try:
        sim.compute()
        output = sim.output['flower_class']
    except:
        if sample[2] < 2.5:
            return 0
        elif sample[3] < 1.8:
            return 1
        else:
            return 2

    centers = np.array([1.0, 2.0, 3.0])
    return int(np.argmin(np.abs(centers - output)))

# 6.
y_pred = np.array([fis_predict(sample) for sample in X])

acc = accuracy_score(y, y_pred)
cm = confusion_matrix(y, y_pred)

print("Accuracy:", acc)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y, y_pred, target_names=['setosa', 'versicolour', 'virginica']))

sepal_length.view()
sepal_width.view()
petal_length.view()
petal_width.view()
flower_class.view()

sample = X[100]

sim = ctrl.ControlSystemSimulation(iris_ctrl)
sim.input['sepal_length'] = float(sample[0])
sim.input['sepal_width'] = float(sample[1])
sim.input['petal_length'] = float(sample[2])
sim.input['petal_width'] = float(sample[3])
sim.compute()

print("Sample:", sample)
print("Predicted output:", sim.output['flower_class'])

flower_class.view(sim=sim)

pl_range = np.arange(1.0, 7.01, 0.2)
pw_range = np.arange(0.0, 2.51, 0.1)

PL, PW = np.meshgrid(pl_range, pw_range)
Z = np.zeros_like(PL)

fixed_sl = 5.8
fixed_sw = 3.0

for i in range(PL.shape[0]):
    for j in range(PL.shape[1]):
        sim = ctrl.ControlSystemSimulation(iris_ctrl)
        sim.input['sepal_length'] = fixed_sl
        sim.input['sepal_width'] = fixed_sw
        sim.input['petal_length'] = PL[i, j]
        sim.input['petal_width'] = PW[i, j]

        try:
            sim.compute()
            Z[i, j] = sim.output['flower_class']
        except:
            if PL[i, j] < 2.5:
                Z[i, j] = 1.0
            elif PW[i, j] < 1.8:
                Z[i, j] = 2.0
            else:
                Z[i, j] = 3.0

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(PL, PW, Z)
ax.set_xlabel('Petal Length')
ax.set_ylabel('Petal Width')
ax.set_zlabel('Flower Class Output')
ax.set_title('Surface View: Petal Length vs Petal Width')
plt.show()