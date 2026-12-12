import React, { useState } from "react";
import {
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signOut,
} from "firebase/auth";
import { fireAuth } from "./firebase";

export const LoginForm = () => {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  // 新規ユーザー作成
  const handleSignUp = (e) => {
    e.preventDefault();
    createUserWithEmailAndPassword(fireAuth, email, password)
      .then((res) => {
        alert("ユーザーを作成してログインしました: " + res.user.email);
        setEmail("");
        setPassword("");
      })
      .catch((err) => {
        alert("作成エラー: " + err.message);
      });
  };

  // ログイン
  const handleSignIn = (e) => {
    e.preventDefault();
    signInWithEmailAndPassword(fireAuth, email, password)
      .then((res) => {
        alert("ログインしました: " + res.user.email);
        setEmail("");
        setPassword("");
      })
      .catch((err) => {
        alert("ログインエラー: " + err.message);
      });
  };

  // ログアウト
  const handleSignOut = () => {
    signOut(fireAuth)
      .then(() => {
        alert("ログアウトしました");
      })
      .catch((err) => {
        alert("ログアウトエラー: " + err.message);
      });
  };

  return (
    <div>
      <form>
        <div>
          <label>
            メールアドレス：
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="example@example.com"
            />
          </label>
        </div>
        <div>
          <label>
            パスワード：
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="6文字以上"
            />
          </label>
        </div>
        <button type="button" onClick={handleSignUp}>
          新規登録
        </button>
        <button type="button" onClick={handleSignIn}>
          ログイン
        </button>
      </form>

      <button type="button" onClick={handleSignOut}>
        ログアウト
      </button>
    </div>
  );
};