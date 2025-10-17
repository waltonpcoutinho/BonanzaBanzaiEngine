from pathlib import Path

from yfpy.query import YahooFantasySportsQuery

def get_game_id(season):
   '''
   set desired Yahoo Fantasy Sports game ID (see the get_all_yahoo_fantasy_game_keys query to retrieve values)
   '''
   seasondict = {
      2024: 454,
      2025: 466
   }
   game_id = seasondict.get(season, None)
   return game_id

query = YahooFantasySportsQuery(
   league_id="103434",
   game_code="nba",
   game_id=get_game_id(2024),
   yahoo_consumer_key="dj0yJmk9WGVZSFJ2Nk1ZTk1tJmQ9WVdrOU9WTTNkWEoxVjNvbWNHbzlNQT09JnM9Y29uc3VtZXJzZWNyZXQmc3Y9MCZ4PWE5",
   yahoo_consumer_secret="12ba9b98efdb6b5f6fa347deaf53f18f3430536b",
   env_file_location=Path(".env")
)

# print(repr(query.get_all_yahoo_fantasy_game_keys()))
# print(repr(query.get_current_game_info()))
# print(repr(query.get_current_game_metadata()))

players = query.get_league_players(player_count_limit=10, player_count_start=0)

for player in players:
   player_key = player.player_key
   player_stats = query.get_player_stats_for_season(player_key, limit_to_league_stats=True)
   print(player_stats)
   input("...")