/**
 * Neon Auth (Managed Better Auth) browser client wrapper for Astro SSG.
 * Handles Google / GitHub OAuth sign-in, session restoration, and cached 15-min JWTs.
 */

import { createAuthClient } from '@neon/auth';
import { BetterAuthVanillaAdapter } from '@neon/auth/vanilla/adapters';

export interface AuthUser {
  id: string;
  name?: string | null;
  email?: string | null;
  image?: string | null;
}

type AuthClientInstance = ReturnType<typeof createAuthClient>;

let client: AuthClientInstance | null = null;
let cachedToken: string | null = null;
let cachedTokenAt = 0;
const TOKEN_TTL_MS = 10 * 60 * 1000; // Refresh before 15-min EdDSA JWT expiry

export function initAuthClient(authUrl: string): boolean {
  const trimmed = authUrl.trim().replace(/\/+$/, '');
  if (!trimmed) {
    client = null;
    return false;
  }
  client = createAuthClient(trimmed, {
    adapter: BetterAuthVanillaAdapter(),
  });
  return true;
}

export function isAuthEnabled(): boolean {
  return client !== null;
}

export async function getCurrentUser(): Promise<AuthUser | null> {
  if (!client) return null;
  try {
    const res = await client.getSession();
    const user = res?.data?.user;
    if (!user?.id) return null;
    return {
      id: user.id,
      name: user.name ?? null,
      email: user.email ?? null,
      image: user.image ?? null,
    };
  } catch {
    return null;
  }
}

export async function getAccessToken(forceRefresh = false): Promise<string | null> {
  if (!client) return null;
  const now = Date.now();
  if (!forceRefresh && cachedToken && now - cachedTokenAt < TOKEN_TTL_MS) {
    return cachedToken;
  }
  try {
    const res = await client.token();
    const token = res?.data?.token ?? null;
    if (token) {
      cachedToken = token;
      cachedTokenAt = now;
    } else {
      cachedToken = null;
      cachedTokenAt = 0;
    }
    return token;
  } catch {
    cachedToken = null;
    cachedTokenAt = 0;
    return null;
  }
}

export async function signInWithSocial(provider: 'google' | 'github'): Promise<void> {
  if (!client) {
    throw new Error('Authentication is not configured.');
  }
  const res = await client.signIn.social({
    provider,
    callbackURL: window.location.origin,
  });
  if (res?.error) {
    throw new Error(res.error.message || `Failed to sign in with ${provider}.`);
  }
}

export async function signOutUser(): Promise<void> {
  cachedToken = null;
  cachedTokenAt = 0;
  if (!client) return;
  try {
    await client.signOut();
  } catch {
    // Ignore sign-out network errors; local state is cleared
  }
}
