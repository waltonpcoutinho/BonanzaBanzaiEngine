import pandas as pd
import numpy as np
from scipy import stats
import math

class FantasyBasketballDraftOptimizer:
   def __init__(self, players_df, draft_position, total_teams=10):
      self.players_df = players_df.copy()
      self.draft_position = draft_position
      self.total_teams = total_teams
      self.current_pick = 0
      self.my_roster = {
         'PG': [], 'SG': [], 'G': [], 'SF': [], 'PF': [], 'F': [], 'C': [], 
         'Util': [], 'BN': [], 'IL': []
      }
      self.other_rosters = [{
         'PG': [], 'SG': [], 'G': [], 'SF': [], 'PF': [], 'F': [], 'C': [], 
         'Util': [], 'BN': [], 'IL': []
      } for _ in range(total_teams - 1)]
      
      # Position priorities and requirements
      self.position_requirements = {
         'PG': 1, 'SG': 1, 'G': 1, 'SF': 1, 'PF': 1, 'F': 1, 'C': 2, 'Util': 2, 'BN': 3, 'IL': 2
      }
      self.position_priority = ['C', 'PG', 'PF', 'SF', 'SG', 'F']
      self.guard_positions = ['PG', 'SG', 'G']
      self.forward_positions = ['SF', 'PF', 'F']
      
      self.available_players = None
      self._preprocess_data()
   
   def _preprocess_data(self):
      """Clean and preprocess the player data"""
      # Remove injured players
      self.players_df = self.players_df[self.players_df['INJ?'] == 0].copy()
      
      # Clean and convert numeric columns
      numeric_columns = ['Pre-Season', 'Current', 'GP*', 'MPG', 'FGM/A*', 'FG%', 'FTM/A*', 'FT%', 
                        '3PTM', 'PTS', 'REB', 'AST', 'ST', 'BLK']# 'TO']
      
      for col in numeric_columns:
         if col in ['FGM/A*', 'FTM/A*']:
            # Handle field goal and free throw percentages (already in decimal form)
            self.players_df[col] = pd.to_numeric(self.players_df[col], errors='coerce')
         elif col == 'MPG':
            # Convert minutes to numeric (handle the time format)
            self.players_df[col] = self.players_df[col].astype(str).str.split(':').str[0].astype(float)
         else:
            self.players_df[col] = pd.to_numeric(self.players_df[col], errors='coerce')
      
      # Calculate composite rank (65% Pre-season, 35% Current)
      self.players_df['Composite_Rank'] = (
         0.65 * self.players_df['Pre-Season'] + 0.35 * self.players_df['Current']
      )
      
      # Calculate z-scores for statistical categories
      self._calculate_player_values()
      
      # Initialize available players
      self.available_players = self.players_df.copy()
   
   def _calculate_player_values(self):
      """Calculate player values using z-score analysis for head-to-head categories"""
      # Categories for head-to-head comparison
      categories = ['PTS', 'REB', 'AST', 'ST', 'BLK', '3PTM', 'FG%', 'FT%']#, 'TO']
      
      # For TO, lower is better, so we'll invert the z-score
      for category in categories:
         if category == 'TO':
            pass
            ## For turnovers, lower values are better
            #mean_val = self.players_df[category].mean()
            #std_val = self.players_df[category].std()
            #if std_val > 0:
            #   self.players_df[f'{category}_z'] = -(self.players_df[category] - mean_val) / std_val
            #else:
            #   self.players_df[f'{category}_z'] = 0
         else:
            # For other categories, higher values are better
            mean_val = self.players_df[category].mean()
            std_val = self.players_df[category].std()
            if std_val > 0:
               self.players_df[f'{category}_z'] = (self.players_df[category] - mean_val) / std_val
            else:
               self.players_df[f'{category}_z'] = 0
      
      # Calculate total z-score (sum across all categories)
      z_columns = [f'{cat}_z' for cat in categories]
      self.players_df['Total_Z_Score'] = self.players_df[z_columns].sum(axis=1)
      
      # Combine statistical value with composite rank
      # Normalize both to similar scales and combine
      rank_min = self.players_df['Composite_Rank'].min()
      rank_max = self.players_df['Composite_Rank'].max()
      z_min = self.players_df['Total_Z_Score'].min()
      z_max = self.players_df['Total_Z_Score'].max()
      
      if rank_max > rank_min:
         normalized_rank = 1 - (self.players_df['Composite_Rank'] - rank_min) / (rank_max - rank_min)
      else:
         normalized_rank = 1
      
      if z_max > z_min:
         normalized_z = (self.players_df['Total_Z_Score'] - z_min) / (z_max - z_min)
      else:
         normalized_z = 0
      
      # Final player value: 20% statistical value, 80% rank value
      self.players_df['Player_Value'] = 0.2 * normalized_z + 0.8 * normalized_rank
   
   def get_position_needs(self, roster):
      """Determine which positions need to be filled, ordered by priority"""
      needs = []
      
      # Check starting positions first
      for position in self.position_priority:
         if position in ['C', 'PG', 'SG', 'SF', 'PF']:
            current_count = len(roster[position])
            required = self.position_requirements[position]
            if current_count < required:
               needs.append((position, required - current_count))
      
      # Check G and F positions (can be filled by multiple positions)
      for position in ['G', 'F']:
         current_count = len(roster[position])
         required = self.position_requirements[position]
         if current_count < required:
            needs.append((position, required - current_count))
      
      # Check Util positions
      current_util = len(roster['Util'])
      required_util = self.position_requirements['Util']
      if current_util < required_util:
         needs.append(('Util', required_util - current_util))
      
      # Check bench positions
      current_bn = len(roster['BN'])
      required_bn = self.position_requirements['BN']
      if current_bn < required_bn:
         needs.append(('BN', required_bn - current_bn))
      
      return needs
   
   def can_play_position(self, player_positions, target_position):
      """Check if a player can play the target position"""
      if target_position in ['BN', 'Util', 'IL']:
         return True  # Any player can fill bench/util spots
      
      player_pos_list = [pos.strip() for pos in player_positions.split(',')]
      
      if target_position in player_pos_list:
         return True
      
      # Handle G position (can be filled by PG or SG)
      if target_position == 'G' and any(pos in ['PG', 'SG'] for pos in player_pos_list):
         return True
      
      # Handle F position (can be filled by SF or PF)
      if target_position == 'F' and any(pos in ['SF', 'PF'] for pos in player_pos_list):
         return True
      
      return False
   
   def get_primary_position(self, player_positions):
      """Get the primary position (first listed position)"""
      return player_positions.split(',')[0].strip()
   
   def get_position_flexibility(self, player_positions):
      """Calculate position flexibility score"""
      positions = [pos.strip() for pos in player_positions.split(',')]
      flexibility = len(positions)
      
      # Bonus for covering both guard and forward spots
      has_guard = any(pos in ['PG', 'SG'] for pos in positions)
      has_forward = any(pos in ['SF', 'PF'] for pos in positions)
      
      if has_guard and has_forward:
         flexibility += 1
      
      return flexibility
   
   def simulate_opponent_picks(self, available_players, pick_number):
      """Simulate opponent picks based on their roster needs and position priorities"""
      # Determine which team is picking
      team_index = (pick_number - 1) % self.total_teams
      if team_index == self.draft_position - 1:
         return available_players  # This is our pick, no simulation needed
      
      opponent_roster = self.other_rosters[team_index - (1 if team_index > self.draft_position - 1 else 0)]
      
      # Get opponent's position needs
      needs = self.get_position_needs(opponent_roster)
      
      # Filter available players that can fill opponent's needs
      best_player = None
      best_value = -float('inf')
      
      for _, player in available_players.iterrows():
         player_value = player['Player_Value']
         flexibility = self.get_position_flexibility(player['Pos'])
         
         # Check if player fills a need
         fills_need = False
         for position, _ in needs:
            if self.can_play_position(player['Pos'], position):
               fills_need = True
               break
         
         if fills_need:
            # Apply flexibility bonus
            adjusted_value = player_value * (1 + 0.1 * flexibility)
            if adjusted_value > best_value:
               best_value = adjusted_value
               best_player = player
      
      # If no player fills a need, take best available
      if best_player is None:
         best_player = available_players.loc[available_players['Player_Value'].idxmax()]
      
      # Remove the picked player
      available_players = available_players[available_players['Players'] != best_player['Players']]
      
      return available_players
   
   def get_top_options(self, available_players, num_options=5):
      """Get top alternative options for the current pick"""
      my_needs = self.get_position_needs(self.my_roster)
      
      options = []
      
      for _, player in available_players.iterrows():
         player_value = player['Player_Value']
         flexibility = self.get_position_flexibility(player['Pos'])
         primary_pos = self.get_primary_position(player['Pos'])
         
         # Calculate need score based on position priorities
         need_score = 0
         for position, urgency in my_needs:
            if self.can_play_position(player['Pos'], position):
               # Higher priority positions get higher scores
               priority_index = self.position_priority.index(primary_pos) if primary_pos in self.position_priority else len(self.position_priority)
               position_score = (len(self.position_priority) - priority_index) * urgency
               need_score += position_score
         
         # If no specific need, consider bench value
         if need_score == 0 and len(my_needs) == 0:
            need_score = 0.5  # Base value for bench players
         
         # Combine player value, flexibility, and need score
         total_score = player_value * (1 + 0.05 * flexibility + 0.1 * need_score)
         
         options.append({
            'player': player,
            'score': total_score,
            'value': player_value,
            'flexibility': flexibility,
            'need_score': need_score
         })
      
      # Sort by score and return top options
      options.sort(key=lambda x: x['score'], reverse=True)
      return options[:num_options]
   
   def make_my_pick(self, available_players):
      """Make our pick based on roster needs and player value"""
      options = self.get_top_options(available_players, num_options=1)
      return options[0]['player'] if options else None
   
   def add_player_to_roster(self, player, roster):
      """Add a player to the appropriate roster spot"""
      positions = [pos.strip() for pos in player['Pos'].split(',')]
      primary_pos = positions[0]
      
      # Try to fill specific positions first
      for position in ['PG', 'SG', 'SF', 'PF', 'C']:
         if position in positions and len(roster[position]) < self.position_requirements[position]:
            roster[position].append(player['Players'])
            return
      
      # Try to fill G position
      if any(pos in ['PG', 'SG'] for pos in positions) and len(roster['G']) < self.position_requirements['G']:
         roster['G'].append(player['Players'])
         return
      
      # Try to fill F position
      if any(pos in ['SF', 'PF'] for pos in positions) and len(roster['F']) < self.position_requirements['F']:
         roster['F'].append(player['Players'])
         return
      
      # Fill Util spots
      if len(roster['Util']) < self.position_requirements['Util']:
         roster['Util'].append(player['Players'])
         return
      
      # Fill bench spots
      if len(roster['BN']) < self.position_requirements['BN']:
         roster['BN'].append(player['Players'])
         return
      
      # As last resort, fill IL
      if len(roster['IL']) < self.position_requirements['IL']:
         roster['IL'].append(player['Players'])
   
   def generate_draft_plan_with_options(self, rounds=13, options_per_round=5):
      """Generate the complete draft plan with alternative options for each pick"""
      draft_order = []
      available_players = self.available_players.copy()
      
      for round_num in range(1, rounds + 1):
         for pick_number in range(1, self.total_teams + 1):
            self.current_pick += 1
            
            # Determine which team is picking
            team_index = (pick_number - 1) % self.total_teams
            
            if team_index == self.draft_position - 1:
               # Our pick - get top options
               options = self.get_top_options(available_players, num_options=options_per_round)
               
               if options:
                  # Use the top option as our pick
                  our_pick = options[0]['player']
                  alternative_options = [opt['player'] for opt in options[1:]]
                  
                  draft_order.append({
                     'Round': round_num,
                     'Pick': self.current_pick,
                     'Team': 'Your Team',
                     'Player': our_pick['Players'],
                     'Position': our_pick['Pos'],
                     'Value': our_pick['Player_Value'],
                     'Options': alternative_options
                  })
                  
                  self.add_player_to_roster(our_pick, self.my_roster)
                  available_players = available_players[available_players['Players'] != our_pick['Players']]
            else:
               # Opponent pick (simulated)
               available_players = self.simulate_opponent_picks(available_players, pick_number)
      
      return draft_order

# Usage example
def optimize_draft_with_options(csv_file_path, draft_position, total_teams=10, options_per_round=5):
   # Load the data
   players_df = pd.read_csv(csv_file_path)
   
   # Create optimizer
   optimizer = FantasyBasketballDraftOptimizer(players_df, draft_position, total_teams)
   
   # Generate draft plan with options
   draft_plan = optimizer.generate_draft_plan_with_options(options_per_round=options_per_round)
   
   # Filter to show only our picks
   our_picks = [pick for pick in draft_plan if pick['Team'] == 'Your Team']
   
   return our_picks, optimizer.my_roster

# Example usage
if __name__ == "__main__":
   # Replace with your actual CSV file path
   csv_path = "PlayerRank_Final_List.csv"

   # Read draft position from command line input
   draft_pos = int(input("Enter your draft position (1-10) and then press Enter: "))
   # draft_pos = 5  # Example: drafting from 5th position
   
   our_picks, final_roster = optimize_draft_with_options(csv_path, draft_pos, options_per_round=5)
   
   print("DRAFT OPTIMIZATION RESULTS")
   print("=" * 50)
   print(f"Drafting from position: {draft_pos}")
   print(f"Total picks: {len(our_picks)}")
   print("\nYOUR DRAFT PICKS WITH ALTERNATIVES:")
   print("-" * 50)
   
   for pick in our_picks:
      # Clean player name for display
      main_player = pick['Player'].split('Player')[0].split('Video')[0].split('GTD')[0].strip()
      
      print(f"Round {pick['Round']}, Pick {pick['Pick']}: {main_player} ({pick['Position']}) - Value: {pick['Value']:.3f}")
      
      # Show alternative options
      if pick['Options']:
         print(f"    Alternatives: ", end="")
         alt_names = []
         for alt_player in pick['Options']:
            alt_name = alt_player['Players'].split('Player')[0].split('Video')[0].split('GTD')[0].strip()
            alt_names.append(f"{alt_name} ({alt_player['Pos']})")
         
         print(", ".join(alt_names))
      print()
   
   print("\nFINAL ROSTER:")
   print("-" * 50)
   for position, players in final_roster.items():
      if players:
         clean_players = [p.split('Player')[0].split('Video')[0].split('GTD')[0].strip() for p in players]
         print(f"{position}: {clean_players}")
