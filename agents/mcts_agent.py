# Student agent: Add your own agent here
from agents.agent import Agent
from store import register_agent
import sys
import numpy as np
from copy import deepcopy
import time
from helpers import random_move, count_capture, execute_move, check_endgame, get_valid_moves

@register_agent("mcts_agent")
class MCTSAgent(Agent):
  """
  A class for your implementation. Feel free to use this class to
  add any helper functionalities needed for your agent.
  """
  GENERATION_TIME = 0.5 # Max time to generate the search tree
  SEARCH_TIME = 1.45 # Max time to fnid a move in the search tree with the corresponding heuristic

  def __init__(self):
    super(MCTSAgent, self).__init__()
    self.name = "MCTSAgent"
    self.root = None

  def step(self, chess_board, player, opponent):
    """
    Implement the step function of your agent here.
    You can use the following variables to access the chess board:
    - chess_board: a numpy array of shape (board_size, board_size)
      where 0 represents an empty spot, 1 represents Player 1's discs (Blue),
      and 2 represents Player 2's discs (Brown).
    - player: 1 if this agent is playing as Player 1 (Blue), or 2 if playing as Player 2 (Brown).
    - opponent: 1 if the opponent is Player 1 (Blue), or 2 if the opponent is Player 2 (Brown).

    You should return a tuple (r,c), where (r,c) is the position where your agent
    wants to place the next disc. Use functions in helpers to determine valid moves
    and more helpful tools.

    Please check the sample implementation in agents/random_agent.py or agents/human_agent.py for more details.
    """

    # Some simple code to help you with timing. Consider checking 
    # time_taken during your search and breaking with the best answer
    # so far when it nears 2 seconds.
    start_time = time.time()

    # Determine the current game phase based on the number of discs on the board
    total_discs = np.sum(chess_board != 0)
    board_area = chess_board.shape[0] ** 2
    game_phase = total_discs / board_area

    # Adjust the search time based on the game phase
    if game_phase < 0.3:  # Early game
      self.GENERATION_TIME = 0.35
      self.SEARCH_TIME = 1.6
    elif game_phase > 0.7:  # Endgame
      self.GENERATION_TIME = 0.55
      self.SEARCH_TIME = 1.4
    else:  # Midgame
      self.GENERATION_TIME = 0.5
      self.SEARCH_TIME = 1.45

    # Initialize search tree otherwise update root node from opponent move
    simulated_board = deepcopy(chess_board)
    self.root = TreeNode(simulated_board, player)
    
    # Expand current tree
    self.nodes_to_expand = expand_with_time_limit(self.root, self.GENERATION_TIME)

    # Search tree for best move
    max_simulation_depth = 10
    best_move = monte_carlo_tree_search(self.root, player, self.SEARCH_TIME, max_simulation_depth)

    # Get all legal moves for the current player
    if best_move == None:
      return random_move(chess_board, player)
    
    time_taken = time.time() - start_time

    return best_move.move

def evaluate(board, player, opponent):
  """
  Evaluate the board state based on multiple factors.
  """
  opponent = 3 - player

  # Board dimensions
  board_size = board.shape[0]
  corners = [(0, 0), (0, board_size-1), (board_size-1, 0), (board_size-1, board_size-1)]
  danger_zones = [(0, 1), (1, 0), (1, 1),
                (0, board_size-2), (1, board_size-1), (1, board_size-2),
                (board_size-2, 0), (board_size-1, 1), (board_size-2, 1),
                (board_size-2, board_size-2), (board_size-1, board_size-2), (board_size-2, board_size-1)]
  
  # Coin parity score
  player_coins = np.sum(board == player)
  opponent_coins = np.sum(board == opponent)
  if player_coins + opponent_coins != 0:
    coin_parity_score = 100 * (player_coins - opponent_coins) / (player_coins + opponent_coins)
  else:
    coin_parity_score = 0

  # Mobility score
  player_moves = len(get_valid_moves(board, player))
  opponent_moves = len(get_valid_moves(board, opponent))
  if player_moves + opponent_moves != 0:
    mobility_score = 100 * (player_moves - opponent_moves) / (player_moves + opponent_moves)
  else:
    mobility_score = 0

  # Corner score
  player_corners = sum(1 for corner in corners if board[corner] == player)
  opponent_corners = sum(1 for corner in corners if board[corner] == opponent)
  if player_corners + opponent_corners != 0:
    corner_score = 100 * (player_corners - opponent_corners) / (player_corners + opponent_corners)
  else:
    corner_score = 0

  # Danger zone score
  player_danger = sum(1 for dz in danger_zones if board[dz] == player)
  opponent_danger = sum(1 for dz in danger_zones if board[dz] == opponent)
  if player_danger + opponent_danger != 0:
    danger_score = -50 * (player_danger - opponent_danger) / (player_danger + opponent_danger)
  else:
    danger_score = 0

  # Frontier stability score
  player_frontier = 0
  opponent_frontier = 0
  directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
  for x in range(board_size):
    for y in range(board_size):
      if board[x, y] == player:
        for dx, dy in directions:
          nx, ny = x + dx, y + dy
          if 0 <= nx < board_size and 0 <= ny < board_size and board[nx, ny] == 0:
            player_frontier += 1
            break
      elif board[x, y] == opponent:
        for dx, dy in directions:
          nx, ny = x + dx, y + dy
          if 0 <= nx < board_size and 0 <= ny < board_size and board[nx, ny] == 0:
            opponent_frontier += 1
            break
  if player_frontier + opponent_frontier != 0:
    frontier_score = -100 * (player_frontier - opponent_frontier) / (player_frontier + opponent_frontier)
  else:
    frontier_score = 0

  # Dynamic weights based on game phase
  total_discs = player_coins + opponent_coins
  total_squares = board_size ** 2
  game_phase = total_discs / total_squares  # Ranges from 0 (early) to 1 (endgame)

  coin_parity_weight = 10 * (1 - game_phase) + 30 * game_phase
  mobility_weight = 20
  corner_weight = 25
  danger_weight = 15
  frontier_weight = 20 * (1 - game_phase)

  # Weighted heuristic evaluation
  evaluation = (
    coin_parity_weight * coin_parity_score +
    mobility_weight * mobility_score +
    corner_weight * corner_score +
    danger_weight * danger_score +
    frontier_weight * frontier_score
  )
  return evaluation

# Code generated by ChatGPT

class TreeNode:
  def __init__(self, board, player, move=None, parent=None):
    self.board = board  # Current board state
    self.player = player  # Player to make a move
    self.move = move  # The move that led to this state
    self.children = []  # Child nodes
    self.parent = parent  # Parent node for backtracking if needed

    # Info about the board in the node
    self.cost = evaluate(self.board,self.player,3 - self.player)

    # Attributes for the Monte Carlo search
    self.MCTS_cost = 0
    self.MCTS_visits = 0

  def add_child(self, child_node):
    self.children.append(child_node)

  def print_tree(self, node, depth=0):
    """Recursively prints the tree structure."""
    # Indentation for better visualization of the tree hierarchy
    indent = "  " * depth

    # Print basic information about the node
    print(f"{indent}Move: {node.move if node.move is not None else 'Root'}")
    print(f"{indent}Player: {node.player}")
    print(f"{indent}Player Score: {node.player_score}, Opponent Score: {node.opponent_score}")
    print(f"{indent}MCTS Cost: {node.cost}")
    print(f"{indent}Board state: {node.board}")  # You can format this more neatly if needed
    print("-" * 40)

    # Recursively print each child
    for child in node.children:
        self.print_tree(child, depth + 1)

# Code generated by ChatGPT and modified by @authors

def expand_with_time_limit(root, time_limit):
  start_time = time.time()
  nodes_to_expand = [root]

  while nodes_to_expand and (time.time() - start_time) < time_limit:
    current_node = nodes_to_expand.pop(0)  
    valid_moves = get_valid_moves(current_node.board, current_node.player)
    for move in valid_moves:
      simulated_board = deepcopy(current_node.board)
      execute_move(simulated_board, move, current_node.player)
      next_player = 3 - current_node.player
      child_node = TreeNode(simulated_board, next_player, move, parent=current_node)
      current_node.add_child(child_node)
      nodes_to_expand.append(child_node)  # Queue the new node for further expansion

  return nodes_to_expand

def monte_carlo_tree_search(root, player, time_limit, max_simulation_depth):
  start_time = time.time()
  
  def select(node):
    """Select a node to expand using UCT."""
    if len(node.children) == 0:
      return node
    
    C = 1.4  # Exploration factor
    uct_values = [(child.MCTS_cost / (child.MCTS_visits + 1)) + C * np.sqrt(np.log(node.MCTS_visits + 1) / (child.MCTS_visits + 1)) for child in node.children]
    return node.children[np.argmax(uct_values)]

  def simulate(node):
    """Simulate a random playout."""
    current_node = node
    depth = 0
    while depth < max_simulation_depth:
      depth += 1
      if len(current_node.children) > 0:
        # Choose a random child node
        current_node = np.random.choice(current_node.children)
      else:
        break
    
    # Return the final node's evaluation score
    if current_node.player == player:
      return current_node.cost
    else:
      return current_node.parent.cost

  def backpropagate(node, result):
    """Backpropagate the simulation result up the tree."""
    while node:
        node.MCTS_cost += result  # Update the node's cost
        node.MCTS_visits += 1  # Track the number of visits
        node = node.parent

  # Main MCTS loop
  while (time.time() - start_time) < time_limit:
    # Selection
    selected_node = select(root)

    # Simulation
    simulation_result = simulate(selected_node)

    # Backpropagation
    backpropagate(selected_node, simulation_result)

  # Choose the best move based on the average score
  best_move = None
  best_average_score = float('-inf')
  for child in root.children:
    if child.MCTS_visits > 0:
      average_score = child.MCTS_cost / child.MCTS_visits
      if average_score > best_average_score:
        best_average_score = average_score
        best_move = child

  return best_move