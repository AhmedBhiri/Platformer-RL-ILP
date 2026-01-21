import sys
import pygame

from game.env import PlatformerEnv, Action, Tile


def choose_action(obs) -> Action:
    """
    Priority policy (tight timing first):
      1) BLOCK when projectile is at dist==1 (right in front) and you're on ground
      2) ATTACK when enemy is at dist==1
      3) JUMP when pit is imminent (gap <= 2)
      4) Otherwise DO_NOTHING
    """

    proj_dist = getattr(obs, "projectile_dist", None)
    enemy_dist = getattr(obs, "enemy_dist", None)
    gap_dist = getattr(obs, "gap_dist", None)
    on_ground = getattr(obs, "on_ground", True)

    # 1) Projectile contact timing: must BLOCK at dist==1
    if on_ground and proj_dist == 1:
        return Action.BLOCK

    # 2) Enemy contact timing: must ATTACK at dist==1
    if enemy_dist == 1:
        return Action.ATTACK

    # 3) Pit timing: jump when very close (match your shaping)
    if on_ground and gap_dist is not None and gap_dist <= 2:
        return Action.JUMP

    return Action.DO_NOTHING


def main():
    pygame.init()
    WIDTH, HEIGHT = 1000, 300
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Platformer RL-ILP (Autoplay Policy)")
    clock = pygame.time.Clock()

    env = PlatformerEnv(
        seed=0,
        length=300,
        lookahead=10,
        p_gap=0.08,
        p_enemy=0.08,
        p_shoot=0.02,   # rare projectiles
    )
    obs = env.reset()

    tile_size = 32
    ground_y = HEIGHT - 60
    player_x_px = 200
    jump_height = 60
    tiles_on_screen = WIDTH // tile_size + 2

    font = pygame.font.SysFont(None, 22)
    running = True

    FPS = 30

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        action = choose_action(obs)
        step = env.step(action)
        obs = step.obs

        if step.done:
            obs = env.reset()

        # --- Draw ---
        screen.fill((20, 20, 20))

        start_tile = env.player_x - (player_x_px // tile_size)
        if start_tile < 0:
            start_tile = 0

        # Tiles + enemies
        for i in range(tiles_on_screen):
            tile_index = start_tile + i
            x = i * tile_size

            tile = env.track[tile_index] if 0 <= tile_index < len(
                env.track) else Tile.GROUND
            ground_rect = pygame.Rect(x, ground_y, tile_size, 60)

            if tile == Tile.GROUND:
                pygame.draw.rect(screen, (70, 50, 30), ground_rect)
            elif tile == Tile.GAP:
                pygame.draw.rect(screen, (40, 40, 40), ground_rect, 1)
            elif tile == Tile.ENEMY:
                pygame.draw.rect(screen, (70, 50, 30), ground_rect)
                enemy_rect = pygame.Rect(
                    x + 6, ground_y - 26, tile_size - 12, 26)
                pygame.draw.rect(screen, (200, 50, 50), enemy_rect)

        # Projectiles
        for px in getattr(env, "projectiles", []):
            if start_tile <= px < start_tile + tiles_on_screen:
                i = px - start_tile
                x = i * tile_size
                proj_rect = pygame.Rect(x + 12, ground_y - 32, 8, 8)
                pygame.draw.rect(screen, (240, 220, 80), proj_rect)

        # Player
        y = ground_y - 30
        if not obs.on_ground:
            y -= jump_height

        # ✅ Block stance visual (wider + lower)
        if action == Action.BLOCK and obs.on_ground:
            player_rect = pygame.Rect(
                player_x_px + 2, y + 10, tile_size - 4, 20)
        else:
            player_rect = pygame.Rect(player_x_px + 6, y, tile_size - 12, 30)

        pygame.draw.rect(screen, (70, 130, 255), player_rect)

        # HUD
        hud_lines = [
            "AUTOPLAY POLICY",
            f"x={env.player_x}  t={env.t}",
            f"enemy_dist={getattr(obs,'enemy_dist',None)}  gap_dist={getattr(obs,'gap_dist',None)}  proj_dist={getattr(obs,'projectile_dist',None)}",
            f"on_ground={obs.on_ground}  air_time={getattr(obs,'air_time',None)}",
            f"projectiles={len(getattr(env,'projectiles',[]))}  last_event={env.last_event.value}",
            f"action={action.value}",
            "ESC=quit",
        ]
        for j, text in enumerate(hud_lines):
            img = font.render(text, True, (230, 230, 230))
            screen.blit(img, (10, 10 + 20 * j))

        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
