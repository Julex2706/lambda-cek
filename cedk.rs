//! CESK, call-by-need, WHNF, with readback as part of the machine.
//!
//! ```text
//! <c, e, s, k>  c: Control, e: Env, s: Store, k: Kont
//! {}             empty e
//! k1(x) >> k2    frame k1(x, k2)
//! e[x: i]        insert x = i: Addr
//! s[i: t]        write t: Slot at address i
//! s + t          push t on s, giving a fresh address i = len(s)
//! (Lam(p,b), e)  Clo
//!
//! Control  eval(x: Expr)    evaluating x
//!          ret(v: Value)    returning v
//!          read(v: Value)   reading v back
//!          readn(n: Neutral)  reading n back
//!          reads(i: Addr)   reading the slot at i back
//!          reade(x: Expr)   reading x back in e
//!          out(x: Expr)     finished reading, x is the result so far
//! Expr     Var(x) | Lam(p, b) | App(f, a)
//! Addr     index into the store
//! Env      Name -> Addr
//! Store    Addr -> Slot
//! Slot     Lazy(a: Expr, e: Env)   not evaluated yet
//!          Done(v: Value)          evaluated, reused by every reader
//! Value    Clo(p, b, e) | Neu(Neutral)
//! Neutral  Free(x) | App(n: Neutral, i: Addr)
//! Kont     halt | arg(a: Expr, e: Env) >> k | upd(i: Addr) >> k
//!          | rlam(p) >> k          wrap the body read in Lam(p, _)
//!          | rnarg(i: Addr) >> k   after the function, read slot i
//!          | rearg(a: Expr, e: Env) >> k  after the function, read a in e
//!          | rapp(f: Expr) >> k    build App(f, _) from the argument read
//!
//! start:  <eval(expr), {}, {}, halt>
//! result: <out(x), {}, s, halt>
//!
//! <eval(Var(x)), e, s, k>
//!   -> if x not in e:  <ret(Neu(Free(x))), {}, s, k>
//!      else:           let i = e[x] in match s[i]
//!                        Lazy(a, e'): <eval(a), e', s, upd(i) >> k>
//!                        Done(v):     <ret(v), {}, s, k>
//! <eval(Lam(p, b)), e, s, k>
//!   -> <ret((Lam(p, b), e)), {}, s, k>
//! <eval(App(f, a)), e, s, k>
//!   -> <eval(f), e, s, arg(a, e) >> k>
//! <ret(v), {}, s, upd(i) >> k>
//!   -> <ret(v), {}, s[i: Done(v)], k>
//! <ret(f), {}, s, arg(a, e) >> k>
//!   -> let t = if a is Var(x) and x not in e:  Done(Neu(Free(x)))
//!              else:                           Lazy(a, e)
//!      (a free x is fixed as Free now, in the env it occurred in, so
//!       a binder named x can never capture it later)
//!      let s' = s + t, i = its address
//!      if f is (Lam(p, b), e'):  <eval(b), e'[p: i], s', k>
//!      else f is Neu(n):         <ret(Neu(App(n, i))), {}, s', k>
//! <ret(v), {}, s, halt>
//!   -> <read(v), {}, s, halt>
//!
//! <read((Lam(p, b), e)), {}, s, k>
//!   -> (the binder becomes a free variable named p)
//!      let s' = s + Done(Neu(Free(p))), i = its address
//!      <reade(b), e[p: i], s', rlam(p) >> k>
//! <read(Neu(n)), {}, s, k>
//!   -> <readn(n), {}, s, k>
//! <readn(Free(x)), {}, s, k>
//!   -> <out(Var("#x")), {}, s, k>
//! <readn(App(n, i)), {}, s, k>
//!   -> <readn(n), {}, s, rnarg(i) >> k>
//! <reads(i), {}, s, k>
//!   -> match s[i]
//!        Lazy(a, e'): <reade(a), e', s, k>
//!        Done(v):     <read(v), {}, s, k>
//! <reade(Var(x)), e, s, k>
//!   -> if x in e:      <reads(e[x]), {}, s, k>
//!      else:           <out(Var(x)), {}, s, k>
//! <reade(Lam(p, b)), e, s, k>
//!   -> <read((Lam(p, b), e)), {}, s, k>
//! <reade(App(f, a)), e, s, k>
//!   -> <reade(f), e, s, rearg(a, e) >> k>
//! <out(f), {}, s, rnarg(i) >> k>
//!   -> <reads(i), {}, s, rapp(f) >> k>
//! <out(f), {}, s, rearg(a, e) >> k>
//!   -> <reade(a), e, s, rapp(f) >> k>
//! <out(a), {}, s, rapp(f) >> k>
//!   -> <out(App(f, a)), {}, s, k>
//! <out(b), {}, s, rlam(p) >> k>
//!   -> <out(Lam(p, b)), {}, s, k>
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
    RdLam {
        p: Name,
        k: Box<Kont>,
    },
    RdNeuArg {
        i: Addr,
        k: Box<Kont>,
    },
    RdExprArg {
        a: Expr,
        e: Env,
        k: Box<Kont>,
    },
    RdApp {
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
                cont = Control::Ret(Value::Neu(Neutral::Free(x)));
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
                    Expr::Var(x) if !e.0.contains_key(&x) => {
                        Slot::Done(Value::Neu(Neutral::Free(x)))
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
                // the binder becomes a free variable named "p"
                let i = store.len();
                store.push(Slot::Done(Value::Neu(Neutral::Free(p.clone()))));
                e0.0.insert(p.clone(), i);

                cont = Control::ReadExpr(b);
                env = e0;
                kont = Kont::RdLam {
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
                cont = Control::Out(Expr::Var(format!("#{x}")));
                env = Env::default();
                kont = k;
            }
            (Control::ReadNeutral(Neutral::App { n, i }), _, k) => {
                cont = Control::ReadNeutral(*n);
                env = Env::default();
                kont = Kont::RdNeuArg {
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
                cont = Control::Out(Expr::Var(x));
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
                kont = Kont::RdExprArg {
                    a: *a,
                    e,
                    k: Box::new(k),
                };
            }
            (Control::Out(f), _, Kont::RdNeuArg { i, k }) => {
                cont = Control::ReadSlot(i);
                env = Env::default();
                kont = Kont::RdApp { f, k };
            }
            (Control::Out(f), _, Kont::RdExprArg { a, e, k }) => {
                cont = Control::ReadExpr(a);
                env = e;
                kont = Kont::RdApp { f, k };
            }
            (Control::Out(a), _, Kont::RdApp { f, k }) => {
                cont = Control::Out(Expr::App {
                    f: Box::new(f),
                    a: Box::new(a),
                });
                env = Env::default();
                kont = *k;
            }
            (Control::Out(b), _, Kont::RdLam { p, k }) => {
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
    let expr = Expr::App {
        f: Box::new(Expr::Lam {
            p: "x".into(),
            b: Box::new(Expr::Lam {
                p: "alpha".into(),
                b: Box::new(Expr::Var("x".into())),
            }),
        }),
        a: Box::new(Expr::Var("alpha".into())),
    };

    let result = eval(expr);

    println!("result: {result:?}");
}
