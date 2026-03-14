# Second agent: Add your own agent here
from agents.agent import Agent
from store import register_agent
import sys
import numpy as np
from copy import deepcopy
import time
from helpers import random_move, count_capture, execute_move, check_endgame, get_valid_moves

# I will implement minimax with alpha-beta pruning

@register_agent("second_agent")
class SecondAgent(Agent):
  """
  A class for your implementation. Feel free to use this class to
  add any helper functionalities needed for your agent.
  """


  def __init__(self):
    super(SecondAgent, self).__init__()
    self.name = "SecondAgent"

  def evaluate(self, board, player, opponent):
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

  def minimax(self, chess_board, player, opponent, depth, alpha, beta, maximizing_player, end_time):
    """
    Minimax algorithm with alpha-beta pruning and time checking
    """
    if time.time() >= end_time:
      raise TimeoutError
    
    if depth == 0 or check_endgame(chess_board, player, opponent):
      return self.evaluate(chess_board, player, opponent)
    
    if maximizing_player:
      max_eval = -sys.maxsize
      for move in get_valid_moves(chess_board, player):
        new_board = deepcopy(chess_board)
        execute_move(new_board, move, player)
        eval = self.minimax(new_board, player, opponent, depth-1, alpha, beta, False, end_time)
        max_eval = max(max_eval, eval)
        alpha = max(alpha, eval)
        if beta <= alpha:
          break
      return max_eval
    else:
      min_eval = sys.maxsize
      for move in get_valid_moves(chess_board, opponent):
        new_board = deepcopy(chess_board)
        execute_move(new_board, move, opponent)
        eval = self.minimax(new_board, player, opponent, depth-1, alpha, beta, True, end_time)
        min_eval = min(min_eval, eval)
        beta = min(beta, eval)
        if beta <= alpha:
          break
      return min_eval

  def step(self, chess_board, player, opponent):
    """
    Implement step function with iterative deepening
    """
    start_time = time.time()
    end_time = start_time + 1.95  # Leave some buffer time for processing and other overheads

    best_move = None
    depth = 5
    
    try:
      while True:
        if time.time() >= end_time:
          raise TimeoutError
          
        current_best_move = None
        best_eval = -sys.maxsize
        
        for move in get_valid_moves(chess_board, player):
          if time.time() >= end_time:
            raise TimeoutError
            
          board_copy = deepcopy(chess_board)
          execute_move(board_copy, move, player)
          eval = self.minimax(board_copy, player, opponent, depth, -sys.maxsize, sys.maxsize, False, end_time)
          
          if eval > best_eval:
            best_eval = eval
            current_best_move = move
        
        best_move = current_best_move
        depth += 1
        
    except TimeoutError:
      pass
    
    time_taken = time.time() - start_time
    print(f"Depth reached: {depth-1}, Time taken: {time_taken:.3f} seconds")
    
    return best_move if best_move else random_move(chess_board, player)