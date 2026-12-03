import { supabase, isSupabaseConfigured } from "./supabase.js";

function getAppPageUrl() {
  return new URL("QuizzAi/index.html", window.location.href).href;
}

function getLoginPageUrl() {
  return new URL("../index.html", window.location.href).href;
}

export function syncUserToStorage(session) {
  if (!session || !session.user) return;
  const user = session.user;
  const meta = user.user_metadata || {};
  const displayName =
    meta.full_name ||
    meta.name ||
    (user.email ? user.email.split("@")[0] : "QuizzAI User");
  const avatarUrl = meta.avatar_url || meta.picture || "";

  localStorage.setItem("authToken", session.access_token || "");
  localStorage.setItem("userName", displayName);
  localStorage.setItem("userEmail", user.email || "");
  localStorage.setItem("userPhoto", avatarUrl);
}

export function clearUserStorage() {
  localStorage.removeItem("authToken");
  localStorage.removeItem("userName");
  localStorage.removeItem("userEmail");
  localStorage.removeItem("userPhoto");
}

export async function getActiveSession() {
  if (!isSupabaseConfigured() || !supabase) return null;
  const { data, error } = await supabase.auth.getSession();
  if (error) {
    console.error("Failed to fetch Supabase session:", error);
    return null;
  }
  return data?.session || null;
}

export async function getAccessToken() {
  const session = await getActiveSession();
  return session?.access_token || localStorage.getItem("authToken") || "";
}

export async function signInWithGoogle() {
  if (!isSupabaseConfigured() || !supabase) {
    throw new Error(
      "Supabase is not configured yet. Add your SUPABASE_URL and SUPABASE_ANON_KEY in supabase.js."
    );
  }

  const { error } = await supabase.auth.signInWithOAuth({
    provider: "google",
    options: {
      redirectTo: getAppPageUrl(),
    },
  });

  if (error) throw error;
}

export async function signInWithEmail(email, password) {
  if (!isSupabaseConfigured() || !supabase) {
    throw new Error(
      "Supabase is not configured yet. Add your SUPABASE_URL and SUPABASE_ANON_KEY in supabase.js."
    );
  }

  const { data, error } = await supabase.auth.signInWithPassword({
    email,
    password,
  });

  if (error) throw error;
  if (data.session) {
    syncUserToStorage(data.session);
  }
  return data;
}

export async function signUpWithEmail(email, password, fullName) {
  if (!isSupabaseConfigured() || !supabase) {
    throw new Error(
      "Supabase is not configured yet. Add your SUPABASE_URL and SUPABASE_ANON_KEY in supabase.js."
    );
  }

  const { data, error } = await supabase.auth.signUp({
    email,
    password,
    options: {
      data: {
        full_name: fullName || email.split("@")[0],
      },
      emailRedirectTo: getAppPageUrl(),
    },
  });

  if (error) throw error;
  if (data.session) {
    syncUserToStorage(data.session);
  }
  return data;
}

export async function signOutUser() {
  clearUserStorage();
  if (isSupabaseConfigured() && supabase) {
    await supabase.auth.signOut();
  }
  window.location.href = getLoginPageUrl();
}

export async function redirectIfAuthenticated() {
  const session = await getActiveSession();
  if (session) {
    syncUserToStorage(session);
    window.location.href = getAppPageUrl();
    return true;
  }
  return false;
}

export async function requireAuthOnAppPage(onUserLoaded) {
  if (!isSupabaseConfigured() || !supabase) {
    if (typeof onUserLoaded === "function") {
      onUserLoaded(null, { configured: false });
    }
    return null;
  }

  const session = await getActiveSession();
  if (!session) {
    clearUserStorage();
    window.location.href = getLoginPageUrl();
    return null;
  }

  syncUserToStorage(session);
  if (typeof onUserLoaded === "function") {
    onUserLoaded(session.user, { configured: true });
  }

  supabase.auth.onAuthStateChange((event, updatedSession) => {
    if (event === "SIGNED_OUT" || !updatedSession) {
      clearUserStorage();
      window.location.href = getLoginPageUrl();
    } else {
      syncUserToStorage(updatedSession);
      if (typeof onUserLoaded === "function") {
        onUserLoaded(updatedSession.user, { configured: true });
      }
    }
  });

  return session;
}
