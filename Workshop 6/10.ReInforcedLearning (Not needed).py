b # Source https://www.gocoder.one/blog/rl-tutorial-with-openai-gym
# https://www.gymlibrary.dev/environments/toy_text/taxi/

# NEEDED with pip install
# gym[toy_text]
# importlib-metadata
# stable_baselines3

# Actions
# There are 6 discrete deterministic actions:
#     0: move south
#     1: move north
#     2: move east
#     3: move west
#     4: pickup passenger
#     5: drop off passenger

# Observations
# Passenger locations:
#     0: R(ed)
#     1: G(reen)
#     2: Y(ellow)
#     3: B(lue)
#     4: in taxi
#     Yellow = taxi, Blue letter = pickup location, Purple letter = drop-off destination

# Destinations:
#     0: R(ed)
#     1: G(reen)
#     2: Y(ellow)
#     3: B(lue)

# Import the required packages
import gym
import numpy as np
import random
import time

# create Taxi environment
env = gym.make('Taxi-v3')

# create a new instance of taxi, and get the initial state
state = env.reset()

# Define the max number of steps
num_steps = 5

# Take a random action and print the output.
for s in range(num_steps+1):
    print(f"step: {s} out of {num_steps}")

    # sample a random action from the list of available actions
    action = env.action_space.sample()

    # perform this action on the environment
    env.step(action)

    # print the new state
    env.render()

    # Introduce some delay for presentation purposes
    time.sleep(1)

# end this instance of the taxi environment
env.close()

# Quality-Agent
#     If it performs the trick correctly (it sits), you'll reward it with a treat (positive feedback)
#     If it doesn't sit correctly, it doesn't get a treat (negative feedback)

#   Rewards
#     -1 per step unless other reward is triggered.
#     +20 delivering passenger.
#     -10 executing “pickup” and “drop-off” actions illegally.

# create Taxi environment
env = gym.make('Taxi-v3')

# create a new instance of taxi, and get the initial state
state = env.reset()

# initialize q-table based on available states and actions
state_size = env.observation_space.n
action_size = env.action_space.n
qtable = np.zeros((state_size, action_size))

# Initialiaze hyperparameters
learning_rate = 0.9
discount_rate = 0.8
epsilon = 1.0
decay_rate = 0.005

# Training variables
num_episodes = 1000
max_steps = 99  # per episode

# Training
for episode in range(num_episodes):

    # reset the environment
    state = env.reset()
    done = False

    # Start going through each step
    for s in range(max_steps):

        # exploration-exploitation tradeoff
        if random.uniform(0, 1) < epsilon:
            # explore
            action = env.action_space.sample()
            # Draw the exploration
            print('Exploring')
            env.render()
        else:
            # exploit
            action = np.argmax(qtable[state, :])
            # Draw the Exploitation
            print('Exploiting')
            env.render()

        # take action and observe reward
        new_state, reward, done, info = env.step(action)

        # Draw the reward observation
        print('Reward')
        env.render()

        # Q-learning algorithm
        qtable[state, action] = qtable[state, action] + learning_rate * (
                    reward + discount_rate * np.max(qtable[new_state, :]
                                                    ) - qtable[state, action])

        # Update to our new state
        state = new_state

        # Stop when we succesfully dropoff the passenger
        if done == True:
            break

    # Decrease epsilon
    epsilon = np.exp(-decay_rate * episode)

print(f"Training completed over {num_episodes} episodes")
input("Press Enter to watch trained agent...")

# watch trained agent
state = env.reset()
done = False
rewards = 0

# Start going through each step
for s in range(max_steps):

    # Prints for readability
    print(f"TRAINED AGENT")
    print("Step {}".format(s + 1))

    # Find the best action possible based on our q-table
    action = np.argmax(qtable[state, :])

    # Perform that action
    new_state, reward, done, info = env.step(action)

    # Add the reward to the previous reward
    rewards += reward

    # Draw the step
    env.render()

    # Introduce some delay for presentation purposes
    time.sleep(1)

    # Print the reward score
    print(f"score: {rewards}")

    # Save this new state as the next state
    state = new_state

    # Stop when we succesfully dropoff the passenger
    if done == True:
        break

# end this instance of the taxi environment
env.close()

