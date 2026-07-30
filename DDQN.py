import numpy as np
import random
from SumTree import SumTree
from minesweeper import HIDDEN
from network import encode_boards


class DoubleDQNAgent:

    def __init__(self, online_network, target_network, **kwargs):
        # Initialize parameters
        self.online_network = online_network
        self.target_network = target_network
        self.rowdim = kwargs['ROWDIM']
        self.coldim = kwargs['COLDIM']
        self.gamma = kwargs['GAMMA']
        self.epsilon = kwargs['EPSILON_INITIAL']
        self.epsilon_decay = kwargs['EPSILON_DECAY']
        self.epsilon_min = kwargs['EPSILON_MIN']
        self.tau = kwargs['TAU']
        self.batch_size = kwargs['EXPERIENCE_REPLAY_BATCH_SIZE']                        
        self.memory_limit = kwargs['AGENT_MEMORY_LIMIT']
        self.num_holdout_states = kwargs['NUM_HOLDOUT_STATES']
        self.per_alpha = kwargs['PER_ALPHA']
        self.per_beta_min = kwargs['PER_BETA_MIN']
        self.per_beta_max = kwargs['PER_BETA_MAX']
        self.per_beta_anneal_steps = kwargs['PER_BETA_ANNEAL_STEPS']
        self.per_epsilon = kwargs['PER_EPSILON']
        self.lr_piecewise = kwargs['LR_PIECEWISE']
        self.lr_decay_steps = kwargs['LR_DECAY_STEPS']

        self.steps = 0
        self.holdout_states = []

        self.lrate = self.lr_piecewise[0]
        self.lrate_decay = []
        for idx in range(0,len(self.lr_piecewise)-1):
            self.lrate_decay.append((self.lr_piecewise[idx] - self.lr_piecewise[idx+1]) \
                                    / (self.lr_decay_steps[idx+1]-self.lr_decay_steps[idx]))
        # Prioritized Experience Replay (PER) parameters
        self.beta_anneal = (self.per_beta_max - self.per_beta_min) / self.per_beta_anneal_steps
        self.per_beta = self.per_beta_min
        self.sumtree = SumTree(self.memory_limit)
        self.memory_length = 0
        
    
    def act(self, state):
        """Pick a tile epsilon-greedily, masking tiles that are already revealed.

        Returns (action, network input, masked Q-values). The Q-values are None
        when exploring, since no forward pass is made.
        """
        flattened_state = state.flatten()
        nn_state = self.reshape_state_for_net(state)
        hidden_mask = flattened_state == HIDDEN

        if self.epsilon > np.random.rand():
            return int(np.random.choice(np.where(hidden_mask)[0])), nn_state, None

        # Direct call instead of predict(): far less per-call overhead for batch size 1
        q_values = np.asarray(self.online_network(nn_state, training=False))[0]
        masked_qvalues = np.ma.masked_array(q_values, mask=~hidden_mask)
        return int(np.argmax(masked_qvalues)), nn_state, masked_qvalues


    def experience_replay(self):
        select_network = self.online_network
        eval_network = self.target_network

        minibatch, tree_indices, weights = self._per_sample()
        row_idx = np.arange(len(minibatch))

        states = np.concatenate([e[5] for e in minibatch], axis=0)
        next_states = np.concatenate([e[6] for e in minibatch], axis=0)
        actions = np.array([e[1] for e in minibatch])
        rewards = np.array([e[2] for e in minibatch], dtype=np.float64)
        dones = np.array([e[4] for e in minibatch], dtype=bool)

        # Three batched passes replace 3 * batch_size single-sample predictions
        new_q_values = select_network.predict(states, verbose=0)
        next_q_online = select_network.predict(next_states, verbose=0)
        next_q_target = eval_network.predict(next_states, verbose=0)

        # SELECT with the online network, EVAL with the target network. Splitting
        # these two roles is what keeps maximization bias out of the bootstrap.
        hidden_mask = np.array([e[3].flatten() == HIDDEN for e in minibatch])
        selected_actions = np.argmax(np.ma.masked_array(next_q_online, mask=~hidden_mask), axis=1)
        bootstrapped = next_q_target[row_idx, selected_actions]
        q_update = np.where(dones, rewards, rewards + self.gamma * bootstrapped)

        # Re-prioritize the sampled transitions by their fresh TD error
        td_error = np.clip(new_q_values[row_idx, actions] - q_update, -1, 1)  # Clip for stability
        priorities = (np.abs(td_error) + self.per_epsilon) ** self.per_alpha
        for tree_idx, priority in zip(tree_indices, priorities):
            self.sumtree.update(tree_idx, priority)

        new_q_values[row_idx, actions] = q_update
        select_network.train_on_batch(states, new_q_values, sample_weight=weights)

        select_network.optimizer.learning_rate.assign(self.lrate_decay_callback())


    def _per_sample(self):
        minibatch = []
        tree_indices = []
        priorities = []
        weights = []

        samples_per_segment = self.sumtree.total() / self.batch_size
        for segment in range(0,self.batch_size):
            seg_start = samples_per_segment * segment
            seg_end = samples_per_segment * (segment + 1)
            sample = random.uniform(seg_start, seg_end)
            (tree_index, priority, experience) = self.sumtree.get(sample)
            # Before the buffer fills, a segment can land on a slot that was never
            # written; resample from the whole tree rather than unpack a zero.
            while not isinstance(experience, tuple):
                sample = random.uniform(0, self.sumtree.total())
                (tree_index, priority, experience) = self.sumtree.get(sample)
            tree_indices.append(tree_index)
            priorities.append(priority)
            minibatch.append(experience)
        
        # Calculate and scale weights for importance sampling
        min_probability = np.min(priorities) / self.sumtree.total()
        max_weight = (min_probability * self.memory_length) ** (-self.per_beta)
        for priority in priorities:
            probability = priority / self.sumtree.total()
            weight = (probability * self.memory_length) ** (-self.per_beta)
            weights.append(weight / max_weight)
            
        return minibatch, tree_indices, np.array(weights)
    

    def remember(self, state, action, reward, next_state, done, nn_state):
        nn_next_state = self.reshape_state_for_net(next_state)
        priority = 1
        experience = (state, action, reward, next_state, done, nn_state, nn_next_state)
        self.sumtree.add(priority, experience)

        if self.memory_length < self.memory_limit: self.memory_length += 1
        # Make copies of the initial states as a holdout set to monitor convergence
        if len(self.holdout_states) < self.num_holdout_states:
            self.holdout_states.append(nn_state)

    
    def reshape_state_for_net(self, state):
        return encode_boards(state)

    def lrate_decay_callback(self):
        # Decays NN learning rate in a piecewise-linear fashion during training
        lr_ds = self.lr_decay_steps

        cond_list = []
        for idx in range(0, len(lr_ds)-1):
            cond_list.append(self.steps >= lr_ds[idx] and self.steps < lr_ds[idx+1])

        func_list = [lambda x=self.steps, lr=a, step_offset=b, decay=c: \
                  lr - (x-step_offset) * decay \
                      for a, b, c in zip(self.lr_piecewise[0:-1], lr_ds[0:-1], self.lrate_decay)]
        func_list.append(self.lr_piecewise[-1]) 
        
        self.lrate = float(np.piecewise(float(self.steps), cond_list, func_list))
        return self.lrate


    def update_beta(self):
        self.per_beta = min(self.per_beta + self.beta_anneal, self.per_beta_max)
        
        
    def update_epsilon(self):
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)


    def update_target_network(self):
        online_network_weights = self.online_network.get_weights()
        target_network_weights = self.target_network.get_weights()
        layer_idx = 0
        for online_weight, target_weight in zip(online_network_weights,target_network_weights):
            updated_weight = target_weight * (1-self.tau) + online_weight * self.tau
            target_network_weights[layer_idx] = updated_weight
            layer_idx += 1
        self.target_network.set_weights(target_network_weights)
        
    
    def save_model_to_disk(self, env_name, episode, timestamp):
        path = f'model/{env_name}_model_online_{episode}_{timestamp}.weights.h5'
        self.online_network.save_weights(path)
        print(f'Saved online network weights to {path}')
        return path


    def preview_lrate_schedule(self, num_points=200):
        """Sample the piecewise-linear LR schedule across training, for plotting.

        Restores the agent's own step/lrate afterwards so this is safe to call
        mid-training.
        """
        saved_steps, saved_lrate = self.steps, self.lrate
        steps = np.linspace(0, self.lr_decay_steps[-1] * 1.2, num_points)
        rates = []
        for step in steps:
            self.steps = step
            rates.append(self.lrate_decay_callback())
        self.steps, self.lrate = saved_steps, saved_lrate
        return steps, np.array(rates)