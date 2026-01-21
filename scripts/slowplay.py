import sys
import pygame

from game.env import PlatformerEnv, Action, Tile


def main():
    pygame.init()
    WIDTH, HEIGHT = 1000, 300
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Platformer RL-ILP (Slow Visual Debug)")
    clock = pygame.time.Clock()

    # --- Environment ---
    env = PlatformerEnv(
        seed=0,
        length=300,
        lookahead=10,
        p_gap=0.08,
        p_enemy=0.08,
        p_shoot=0.02,   # rare projectiles
    )
    obs = env.reset()

    # --- Rendering params ---
    tile_size = 32
    ground_y = HEIGHT - 60
    player_x_px = 200
    jump_height = 60
    tiles_on_screen = WIDTH // tile_size + 2

    # --- Slowdown parameters ---
    FPS = 15
    STEP_EVERY_N_FRAMES = 1
    frame_counter = 0

    font = pygame.font.SysFont(None, 22)
    running = True

    # Jump is edge-triggered (press once = one jump attempt)
    jump_queued = False

    while running:
        clock.tick(FPS)
        frame_counter += 1

        # --- Handle events (edge-trigger jump) ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    jump_queued = True  # queue exactly one jump attempt

        # --- Continuous keys (hold-trigger attack/block) ---
        keys = pygame.key.get_pressed()
        attack_held = keys[pygame.K_a]
        block_held = keys[pygame.K_s] or keys[pygame.K_DOWN]

        # Decide action for THIS step (priority: jump > block > attack)
        action = Action.DO_NOTHING
        if jump_queued:
            action = Action.JUMP
        elif block_held:
            action = Action.BLOCK
        elif attack_held:
            action = Action.ATTACK

        # --- Step env ---
        if frame_counter % STEP_EVERY_N_FRAMES == 0:
            prev_air_time = getattr(obs, "air_time", 0)

            step = env.step(action)
            obs = step.obs

            # Consume jump_queued when the jump was actually "accepted".
            # We detect acceptance by observing that air_time increased vs the previous obs.
            if action == Action.JUMP:
                if getattr(obs, "air_time", 0) > prev_air_time:
                    jump_queued = False
                # Also clear it if we're already in air (avoid "stuck queue" if you spam SPACE mid-air)
                if not getattr(obs, "on_ground", True):
                    jump_queued = False

            if step.done:
                obs = env.reset()
                jump_queued = False

        # --- Draw ---
        screen.fill((20, 20, 20))

        start_tile = env.player_x - (player_x_px // tile_size)
        if start_tile < 0:
            start_tile = 0

        # Draw tiles + enemies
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

        # Draw projectiles (yellow squares)
        for px in getattr(env, "projectiles", []):
            if start_tile <= px < start_tile + tiles_on_screen:
                i = px - start_tile
                x = i * tile_size
                proj_rect = pygame.Rect(x + 12, ground_y - 32, 8, 8)
                pygame.draw.rect(screen, (240, 220, 80), proj_rect)

        # Player position (jump animation)
        y = ground_y - 30
        if not obs.on_ground:
            y -= jump_height

        # Draw player normally (NO squat for block)
        player_rect = pygame.Rect(player_x_px + 6, y, tile_size - 12, 30)
        pygame.draw.rect(screen, (70, 130, 255), player_rect)

        # Visual block indicator: small "shield" bar in front of player when blocking
        if action == Action.BLOCK and obs.on_ground:
            shield_rect = pygame.Rect(
                player_x_px + tile_size - 2, y + 8, 6, 14)
            pygame.draw.rect(screen, (220, 220, 220), shield_rect)

        # HUD
        hud_lines = [
            "SLOW MODE",
            f"x={env.player_x}  t={env.t}",
            f"enemy_dist={getattr(obs,'enemy_dist',None)}  gap_dist={getattr(obs,'gap_dist',None)}  proj_dist={getattr(obs,'projectile_dist',None)}",
            f"on_ground={obs.on_ground}  air_time={getattr(obs,'air_time',None)}",
            f"projectiles={len(getattr(env,'projectiles',[]))}  last_event={env.last_event.value}",
            f"action_sent={action.value}  (SPACE jump, hold S/↓ block, hold A attack)",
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
