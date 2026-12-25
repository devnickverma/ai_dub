"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, ApiError, UserOut } from "@/lib/api";

interface AuthContextValue {
  user: UserOut | null;
  loading: boolean;
  apiOnline: boolean;
  cloudAiReady: boolean;
  voiceCloningReady: boolean;
  refreshUser: () => Promise<UserOut | null>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  loading: true,
  apiOnline: true,
  cloudAiReady: false,
  voiceCloningReady: false,
  refreshUser: async () => null,
  logout: async () => {},
});

let _initialMePromise: Promise<UserOut> | null = null;

function fetchMeOnce(): Promise<UserOut> {
  if (!_initialMePromise) {
    _initialMePromise = api.getMe().finally(() => {
      setTimeout(() => {
        _initialMePromise = null;
      }, 250);
    });
  }
  return _initialMePromise;
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserOut | null>(null);
  const [loading, setLoading] = useState(true);
  const [apiOnline, setApiOnline] = useState(true);

  const refreshUser = useCallback(async () => {
    try {
      const me = await api.getMe();
      setUser(me);
      setApiOnline(true);
      return me;
    } catch (err) {
      setUser(null);
      if (err instanceof ApiError && err.status >= 502) {
        setApiOnline(false);
      }
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetchMeOnce()
      .then((me) => {
        if (active) {
          setUser(me);
          setApiOnline(true);
        }
      })
      .catch((err) => {
        if (!active) return;
        setUser(null);
        if (err instanceof ApiError && err.status >= 502) {
          setApiOnline(false);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    const ping = async () => {
      if (typeof document !== "undefined" && document.visibilityState !== "visible") return;
      try {
        const res = await api.getHealth();
        if (active) setApiOnline(res.status === "ok" && res.database === "connected");
      } catch {
        if (active) setApiOnline(false);
      }
    };
    const timer = setInterval(ping, 30000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const logout = useCallback(async () => {
    try {
      await api.logout();
    } finally {
      setUser(null);
    }
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        apiOnline,
        cloudAiReady: Boolean(user?.cloud_ai_ready),
        voiceCloningReady: Boolean(user?.voice_cloning_ready),
        refreshUser,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
