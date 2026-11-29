#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    Var(usize),
    Lam(Box<Expr>),
    App(Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug, Default)]
struct Env(Vec<Binding>);

#[derive(Clone, Debug)]
enum Binding {
    Thunk(Closure),
    Neutral(usize),
}

#[derive(Clone, Debug)]
struct Closure {
    expr: Expr,
    env: Env,
}

#[derive(Clone, Debug)]
enum Value {
    Closure(Closure),
    Neutral(Neutral),
}

#[derive(Clone, Debug)]
enum Neutral {
    Var(usize),
    App(Box<Neutral>, Closure),
}

#[derive(Debug)]
enum Control {
    Eval(Closure),
    Return(Value),
    Done,
}

#[derive(Debug)]
enum Frame {
    Apply(Closure),
}

#[derive(Debug)]
struct Machine {
    control: Control,
    continuation: Vec<Frame>,
}

impl Machine {
    fn new(expr: Expr) -> Self {
        Self {
            control: Control::Eval(Closure {
                expr,
                env: Env::default(),
            }),
            continuation: Vec::new(),
        }
    }

    fn run(mut self) -> Value {
        loop {

            let _debug = format!("{self:?}");

            match std::mem::replace(&mut self.control, Control::Done) {
                Control::Eval(Closure { expr, env }) => match expr {
                    Expr::Var(index) => match env.0.get(index).cloned() {
                        Some(Binding::Thunk(closure)) => {
                            self.control = Control::Eval(closure);
                        }

                        Some(Binding::Neutral(level)) => {
                            self.control = Control::Return(Value::Neutral(Neutral::Var(level)));
                        }

                        None => {
                            panic!("unbound variable: {index}");
                        }
                    },

                    Expr::Lam(body) => {
                        self.control =
                            Control::Return(Value::Closure(Closure { expr: *body, env }));
                    }

                    Expr::App(function, argument) => {
                        self.continuation.push(Frame::Apply(Closure {
                            expr: *argument,
                            env: env.clone(),
                        }));

                        self.control = Control::Eval(Closure {
                            expr: *function,
                            env,
                        });
                    }
                },

                Control::Return(value) => match self.continuation.pop() {
                    None => return value,

                    Some(Frame::Apply(argument)) => match value {
                        Value::Closure(Closure { expr, mut env }) => {
                            env.0.insert(0, Binding::Thunk(argument));

                            self.control = Control::Eval(Closure { expr, env });
                        }

                        Value::Neutral(neutral) => {
                            self.control = Control::Return(Value::Neutral(Neutral::App(
                                Box::new(neutral),
                                argument,
                            )));
                        }
                    },
                },

                Control::Done => unreachable!(),
            }
        }
    }
}

fn quote(value: Value, depth: usize) -> Expr {
    match value {
        Value::Closure(Closure { expr, mut env }) => {
            env.0.insert(0, Binding::Neutral(depth));

            let value = Machine::new_with_env(expr, env).run();

            Expr::Lam(Box::new(quote(value, depth + 1)))
        }

        Value::Neutral(neutral) => quote_neutral(neutral, depth),
    }
}

fn quote_neutral(neutral: Neutral, depth: usize) -> Expr {
    match neutral {
        Neutral::Var(level) => Expr::Var(depth - level - 1),

        Neutral::App(function, argument) => {
            let function = quote_neutral(*function, depth);

            let argument = Machine::new_closure(argument).run();
            let argument = quote(argument, depth);

            Expr::App(Box::new(function), Box::new(argument))
        }
    }
}

impl Machine {
    fn new_with_env(expr: Expr, env: Env) -> Self {
        Self {
            control: Control::Eval(Closure { expr, env }),
            continuation: Vec::new(),
        }
    }

    fn new_closure(closure: Closure) -> Self {
        Self {
            control: Control::Eval(closure),
            continuation: Vec::new(),
        }
    }
}

pub fn normalize(expr: Expr) -> Expr {
    let value = Machine::new(expr).run();
    quote(value, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_applied_lambda() {
        let expr = Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(1)))))),
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
        );

        let expected = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(0)))));

        assert_eq!(normalize(expr), expected);
    }

    #[test]
    fn normalize_inside_lambda() {
        let expr = Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
            Box::new(Expr::Var(0)),
        )));

        let expected = Expr::Lam(Box::new(Expr::Var(0)));

        assert_eq!(normalize(expr), expected);
    }

    #[test]
    fn preserve_neutral_application() {
        let expr = Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Var(0)),
            Box::new(Expr::Var(0)),
        )));

        assert_eq!(normalize(expr.clone()), expr);
    }

    #[test]
    fn normalize_nested_lambdas() {
        let expr = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
            Box::new(Expr::Var(1)),
        )))));

        let expected = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(1)))));

        assert_eq!(normalize(expr), expected);
    }

    #[test]
    fn unused_divergent_argument() {
        let omega = Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::App(
                Box::new(Expr::Var(0)),
                Box::new(Expr::Var(0)),
            )))),
            Box::new(Expr::Lam(Box::new(Expr::App(
                Box::new(Expr::Var(0)),
                Box::new(Expr::Var(0)),
            )))),
        );

        let expr = Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(0)))))),
            Box::new(omega),
        );

        let expected = Expr::Lam(Box::new(Expr::Var(0)));

        assert_eq!(normalize(expr), expected);
    }
}
