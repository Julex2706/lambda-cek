//! CESK, call-by-need, WHNF, with readback as part of the machine.
//!
//! ```text
//! <c, e, s, k>  c: Control, e: Env, s: Store, k: Kont
//! {}             empty e
//! K1(x) >> k2    frame K1(x, k2)
//! e[x: i]        insert x = i: Addr
//! s[i: t]        write t: Slot at address i
//! s + t          push t on s, giving a fresh address i = len(s)
//! (Lam(p,b), e)  Clo
//! "#x"           the name x with a '#' prefix: marks a real free variable
//!
//! Control  Eval(x: Expr)              evaluating x
//!          Ret(v: Value)              returning v
//!          Read(v: Value)             reading v back
//!          ReadNeutral(n: Neutral)    reading n back
//!          ReadSlot(i: Addr)          reading the slot at i back
//!          ReadExpr(x: Expr)          reading x back in e
//!          Out(x: Expr)               finished reading, x is the result so far
//! Expr     Var(x) | Lam(p, b) | App(f, a)
//! Addr     index into the store
//! Env      Name -> Addr
//! Store    Addr -> Slot
//! Slot     Lazy(a: Expr, e: Env)   not evaluated yet
//!          Done(v: Value)          evaluated, reused by every reader
//! Value    Clo(p, b, e) | Neu(Neutral)
//! Neutral  Free(x) | App(n: Neutral, i: Addr)
//!          (a real free variable is stored as Free("#x"), renamed the
//!           first time it is encountered; a binder read back is stored
//!           as Free(p), plain, so it prints without '#')
//! Kont     Halt | Arg(a: Expr, e: Env) >> k | Upd(i: Addr) >> k
//!          | ReadLam(p) >> k                      wrap the body read in Lam(p, _)
//!          | ReadNeutralArg(i: Addr) >> k         after the function, read slot i
//!          | ReadExprArg(a: Expr, e: Env) >> k    after the function, read a in e
//!          | ReadApp(f: Expr) >> k                build App(f, _) from the argument read
//!
//! start:  <Eval(expr), {}, {}, Halt>
//! result: <Out(x), {}, s, Halt>
//!
//! <Eval(Var(x)), e, s, k>
//!   -> if x not in e:  <Ret(Neu(Free("#x"))), {}, s, k>
//!      else:           let i = e[x] in match s[i]
//!                        Lazy(a, e'): <Eval(a), e', s, Upd(i) >> k>
//!                        Done(v):     <Ret(v), {}, s, k>
//! <Eval(Lam(p, b)), e, s, k>
//!   -> <Ret((Lam(p, b), e)), {}, s, k>
//! <Eval(App(f, a)), e, s, k>
//!   -> <Eval(f), e, s, Arg(a, e) >> k>
//! <Ret(v), {}, s, Upd(i) >> k>
//!   -> <Ret(v), {}, s[i: Done(v)], k>
//! <Ret(f), {}, s, Arg(a, e) >> k>
//!   -> let t = if a is Var(x) and x not in e:  Done(Neu(Free("#x")))
//!              else:                           Lazy(a, e)
//!      (a free x is fixed as Free now, in the env it occurred in, so
//!       a binder named x can never capture it later)
//!      let s' = s + t, i = its address
//!      if f is (Lam(p, b), e'):  <Eval(b), e'[p: i], s', k>
//!      else f is Neu(n):         <Ret(Neu(App(n, i))), {}, s', k>
//! <Ret(v), {}, s, Halt>
//!   -> <Read(v), {}, s, Halt>
//!
//! <Read((Lam(p, b), e)), {}, s, k>
//!   -> (the binder becomes a plain, not renamed, free variable p)
//!      let s' = s + Done(Neu(Free(p))), i = its address
//!      <ReadExpr(b), e[p: i], s', ReadLam(p) >> k>
//! <Read(Neu(n)), {}, s, k>
//!   -> <ReadNeutral(n), {}, s, k>
//! <ReadNeutral(Free(x)), {}, s, k>
//!   -> <Out(Var(x)), {}, s, k>
//! <ReadNeutral(App(n, i)), {}, s, k>
//!   -> <ReadNeutral(n), {}, s, ReadNeutralArg(i) >> k>
//! <ReadSlot(i), {}, s, k>
//!   -> match s[i]
//!        Lazy(a, e'): <ReadExpr(a), e', s, k>
//!        Done(v):     <Read(v), {}, s, k>
//! <ReadExpr(Var(x)), e, s, k>
//!   -> if x in e:      <ReadSlot(e[x]), {}, s, k>
//!      else:           <Out(Var("#x")), {}, s, k>
//! <ReadExpr(Lam(p, b)), e, s, k>
//!   -> <Read((Lam(p, b), e)), {}, s, k>
//! <ReadExpr(App(f, a)), e, s, k>
//!   -> <ReadExpr(f), e, s, ReadExprArg(a, e) >> k>
//! <Out(f), {}, s, ReadNeutralArg(i) >> k>
//!   -> <ReadSlot(i), {}, s, ReadApp(f) >> k>
//! <Out(f), {}, s, ReadExprArg(a, e) >> k>
//!   -> <ReadExpr(a), e, s, ReadApp(f) >> k>
//! <Out(a), {}, s, ReadApp(f) >> k>
//!   -> <Out(App(f, a)), {}, s, k>
//! <Out(b), {}, s, ReadLam(p) >> k>
//!   -> <Out(Lam(p, b)), {}, s, k>
//! ```

use std::collections::HashMap;

type Name = String;

type Addr = usize;

#[derive(Debug, Clone)]
enum Expr {
    Var(Name),
    Lam {
        p: Name,
        b: Box<Expr>,
    },
    App {
        f: Box<Expr>,
        a: Box<Expr>,
    },
}

#[derive(Debug, Clone, Default)]
struct Env(HashMap<Name, Addr>);

#[derive(Debug, Clone)]
enum Slot {
    Lazy(Expr, Env),
    Done(Value),
}

#[derive(Debug, Clone)]
enum Value {
    Clo {
        p: Name,
        b: Expr,
        e: Env,
    },
    Neu(Neutral),
}

#[derive(Debug, Clone)]
enum Neutral {
    Free(Name),
    App {
        n: Box<Neutral>,
        i: Addr,
    },
}

#[derive(Debug)]
enum Control {
    Eval(Expr),
    Ret(Value),
    Read(Value),
    ReadNeutral(Neutral),
    ReadSlot(Addr),
    ReadExpr(Expr),
    Out(Expr),
}

#[derive(Debug)]
enum Kont {
    Halt,
    Arg {
        a: Expr,
        e: Env,
        k: Box<Kont>,
    },
    Upd {
        i: Addr,
        k: Box<Kont>,
    },
    ReadLam {
        p: Name,
        k: Box<Kont>,
    },
    ReadNeutralArg {
        i: Addr,
        k: Box<Kont>,
    },
    ReadExprArg {
        a: Expr,
        e: Env,
        k: Box<Kont>,
    },
    ReadApp {
        f: Expr,
        k: Box<Kont>,
    },
}

fn eval(expr: Expr) -> Expr {
    let (mut cont, mut env, mut store, mut kont) = (
        Control::Eval(expr),
        Env::default(),
        Vec::<Slot>::new(),
        Kont::Halt,
    );

    loop {
        println!("###\n\ncont: {cont:#?}\n\nenv: {env:#?}\n\nstore: {store:#?}\n\nkont: {kont:#?}\n");

        match (cont, env, kont) {
            (Control::Eval(Expr::Var(x)), e, k) if !e.0.contains_key(&x) => {
                // a real free variable, first encountered: rename it now
                cont = Control::Ret(Value::Neu(Neutral::Free(format!("#{x}"))));
                env = Env::default();
                kont = k;
            }
            (Control::Eval(Expr::Var(x)), e, k) => {
                let i = e.0[&x];

                match store[i].clone() {
                    Slot::Lazy(c, e) => {
                        cont = Control::Eval(c);
                        env = e;
                        kont = Kont::Upd {
                            i,
                            k: Box::new(k),
                        };
                    }
                    Slot::Done(v) => {
                        cont = Control::Ret(v);
                        env = Env::default();
                        kont = k;
                    }
                }
            }
            (Control::Eval(Expr::Lam { p, b }), e, k) => {
                cont = Control::Ret(Value::Clo {
                    p,
                    b: *b,
                    e,
                });
                env = Env::default();
                kont = k;
            }
            (Control::Eval(Expr::App { f, a }), e, k) => {
                cont = Control::Eval(*f);
                env = e.clone();
                kont = Kont::Arg {
                    a: *a,
                    e,
                    k: Box::new(k),
                };
            }
            (Control::Ret(v), _, Kont::Upd { i, k }) => {
                store[i] = Slot::Done(v.clone());

                cont = Control::Ret(v);
                env = Env::default();
                kont = *k;
            }
            (Control::Ret(f), _, Kont::Arg { a, e, k }) => {
                let t = match a {
                    // a real free variable, first encountered: rename it now
                    Expr::Var(x) if !e.0.contains_key(&x) => {
                        Slot::Done(Value::Neu(Neutral::Free(format!("#{x}"))))
                    }
                    a => Slot::Lazy(a, e),
                };

                let i = store.len();
                store.push(t);

                if let Value::Clo { p, b, e: mut e0 } = f {
                    cont = Control::Eval(b);
                    e0.0.insert(p, i);
                    env = e0;
                    kont = *k;
                } else {
                    let Value::Neu(n) = f else { unreachable!() };

                    cont = Control::Ret(Value::Neu(
                        Neutral::App {
                            n: Box::new(n),
                            i,
                        },
                    ));
                    env = Env::default();
                    kont = *k;
                }
            }
            (Control::Ret(v), _, Kont::Halt) => {
                cont = Control::Read(v);
                env = Env::default();
                kont = Kont::Halt;
            }
            (Control::Read(Value::Clo { p, b, e: mut e0 }), _, k) => {
                // the binder becomes a plain free variable named "p" (no '#')
                let i = store.len();
                store.push(Slot::Done(Value::Neu(Neutral::Free(p.clone()))));
                e0.0.insert(p.clone(), i);

                cont = Control::ReadExpr(b);
                env = e0;
                kont = Kont::ReadLam {
                    p,
                    k: Box::new(k),
                };
            }
            (Control::Read(Value::Neu(n)), _, k) => {
                cont = Control::ReadNeutral(n);
                env = Env::default();
                kont = k;
            }
            (Control::ReadNeutral(Neutral::Free(x)), _, k) => {
                // the name is already final: "#x" for a real free, "p" for a binder
                cont = Control::Out(Expr::Var(x));
                env = Env::default();
                kont = k;
            }
            (Control::ReadNeutral(Neutral::App { n, i }), _, k) => {
                cont = Control::ReadNeutral(*n);
                env = Env::default();
                kont = Kont::ReadNeutralArg {
                    i,
                    k: Box::new(k),
                };
            }
            (Control::ReadSlot(i), _, k) => match store[i].clone() {
                Slot::Lazy(a, e) => {
                    cont = Control::ReadExpr(a);
                    env = e;
                    kont = k;
                }
                Slot::Done(v) => {
                    cont = Control::Read(v);
                    env = Env::default();
                    kont = k;
                }
            },
            (Control::ReadExpr(Expr::Var(x)), e, k) if e.0.contains_key(&x) => {
                cont = Control::ReadSlot(e.0[&x]);
                env = Env::default();
                kont = k;
            }
            (Control::ReadExpr(Expr::Var(x)), _, k) => {
                // a real free variable that was never evaluated: rename it here
                cont = Control::Out(Expr::Var(format!("#{x}")));
                env = Env::default();
                kont = k;
            }
            (Control::ReadExpr(Expr::Lam { p, b }), e, k) => {
                cont = Control::Read(Value::Clo { p, b: *b, e });
                env = Env::default();
                kont = k;
            }
            (Control::ReadExpr(Expr::App { f, a }), e, k) => {
                cont = Control::ReadExpr(*f);
                env = e.clone();
                kont = Kont::ReadExprArg {
                    a: *a,
                    e,
                    k: Box::new(k),
                };
            }
            (Control::Out(f), _, Kont::ReadNeutralArg { i, k }) => {
                cont = Control::ReadSlot(i);
                env = Env::default();
                kont = Kont::ReadApp { f, k };
            }
            (Control::Out(f), _, Kont::ReadExprArg { a, e, k }) => {
                cont = Control::ReadExpr(a);
                env = e;
                kont = Kont::ReadApp { f, k };
            }
            (Control::Out(a), _, Kont::ReadApp { f, k }) => {
                cont = Control::Out(Expr::App {
                    f: Box::new(f),
                    a: Box::new(a),
                });
                env = Env::default();
                kont = *k;
            }
            (Control::Out(b), _, Kont::ReadLam { p, k }) => {
                cont = Control::Out(Expr::Lam {
                    p,
                    b: Box::new(b),
                });
                env = Env::default();
                kont = *k;
            }
            (Control::Out(x), _, Kont::Halt) => {
                cont = Control::Out(x);
                break;
            }
            _ => unreachable!(),
        }
    }

    let Control::Out(x) = cont else { unreachable!() };

    x
}

fn main() {
    fn var(x: &str) -> Expr {
        Expr::Var(x.into())
    }

    fn lam(p: &str, b: Expr) -> Expr {
        Expr::Lam {
            p: p.into(),
            b: Box::new(b),
        }
    }

    fn app(f: Expr, a: Expr) -> Expr {
        Expr::App {
            f: Box::new(f),
            a: Box::new(a),
        }
    }

    // B = (λx. λy. x y w) (λa. a)
    // never evaluated, only read back (as a lazy neutral argument):
    //   ReadSlot(Lazy), ReadExpr(App/Lam/Var bound/Var free),
    //   ReadExprArg, ReadApp, ReadLam, Read(Clo), ReadSlot(Done binder)
    let b = app(
        lam("x", lam("y", app(app(var("x"), var("y")), var("w")))),
        lam("a", var("a")),
    );

    // P = (λg. g g (z z) B g) (λv. v)
    //
    // eval:  App, Lam, Var (free / Lazy / Done), Arg with Clo and with Neu,
    //        Arg with a free Var (Done) and with an expr (Lazy), Upd, Halt
    // read:  Read(Neu), ReadNeutral(App/Free), ReadNeutralArg, ReadSlot(Lazy/Done),
    //        ReadExpr(Var in env: g), Read(Clo: λv. v), ReadLam, Out at Halt
    let expr = app(
        lam(
            "g",
            app(
                app(
                    app(
                        app(var("g"), var("g")),
                        app(var("z"), var("z")),
                    ),
                    b,
                ),
                var("g"),
            ),
        ),
        lam("v", var("v")),
    );

    let result = eval(expr);

    // expected: ((#z #z) B') (λv. v)
    // with B' = (λx. λy. (x y) #w) (λa. a)
    // binders (v, x, y, a) print plain; only the real frees z and w get '#'
    eprintln!("result: {result:#?}");
}
