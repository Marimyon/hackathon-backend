import React, { useState, useEffect } from "react";
import { onAuthStateChanged } from "firebase/auth";
import { fireAuth } from "./firebase";
import { LoginForm } from "./LoginForm";

const App = () => {
  const [loginUser, setLoginUser] = useState(fireAuth.currentUser);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(fireAuth, (user) => {
      setLoginUser(user);
    });
    return () => unsubscribe();
  }, []);

  return (
    <>
      <LoginForm />
      {loginUser ? (
        <p>ログイン中：{loginUser.email}</p>
      ) : (
        <p>ログインしていません</p>
      )}
    </>
  );
};

export default App;