/// A lambda calculus expression using de Bruijn indices.
///
/// A variable's index counts the number of binders between its occurrence
/// and its corresponding lambda, starting at zero for the nearest binder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// A variable identified by its de Bruijn index.
    Var(usize),

    /// A lambda abstraction containing its body.
    Lam(Box<Expr>),

    /// An application of a function to an argument.
    App(Box<Expr>, Box<Expr>),
}

/// An environment containing bindings for variables.
///
/// Bindings are ordered from newest to oldest, so index zero refers to
/// the most recently introduced binding.
#[derive(Clone, Debug, Default)]
struct Env(Vec<Binding>);

/// A binding stored in an environment.
#[derive(Clone, Debug)]
enum Binding {
    /// An unevaluated expression together with its lexical environment.
    ///
    /// The expression is evaluated only when the corresponding variable
    /// is accessed.
    Thunk(Closure),

    /// A fresh neutral variable identified by its semantic level.
    Neutral(usize),
}

/// An expression together with the environment in which it was defined.
#[derive(Clone, Debug)]
struct Closure {
    /// The expression to evaluate.
    expression: Expr,

    /// The lexical environment belonging to the expression.
    environment: Env,
}

/// The result of evaluating an expression.
#[derive(Clone, Debug)]
enum Value {
    /// An expression that cannot be reduced because its head is unknown.
    Neutral(Neutral),

    /// An expression that has already been reconstructed in normal form.
    Normal(Expr),
}

/// A neutral expression.
///
/// Neutral expressions represent computations that cannot proceed
/// because their function ultimately refers to an unknown variable.
#[derive(Clone, Debug)]
enum Neutral {
    /// An unknown variable identified by its semantic level.
    Var(usize),

    /// An application of a neutral function to an unevaluated argument.
    App(Box<Neutral>, Closure),
}

/// The current operation performed by the machine.
#[derive(Debug)]
enum Control {
    /// Evaluate an expression in the machine's current environment.
    Eval(Expr),

    /// Return an evaluated value to the continuation.
    Return(Value),

    /// Temporary state used while replacing the current control.
    Done,
}

/// The continuation describing the remaining computation.
///
/// Every continuation variant contains the next continuation as its
/// final field. `Done` terminates the continuation chain.
#[derive(Debug)]
enum Kont {
    /// The end of the continuation chain.
    Done,

    /// Apply the current function to an unevaluated argument.
    ///
    /// The environment belongs to the argument's lexical scope.
    Apply(Expr, Env, Box<Kont>),

    /// Reconstruct a neutral expression at the given semantic depth.
    Quote(usize, Box<Kont>),

    /// Reconstruct a lambda abstraction after normalizing its body.
    Lam(usize, Box<Kont>),

    /// Continue reconstructing a neutral application after normalizing
    /// its function.
    NeutralAppFunction(Closure, usize, Box<Kont>),

    /// Finish reconstructing a neutral application after normalizing
    /// its argument.
    NeutralAppArgument(Expr, Box<Kont>),
}

/// The abstract machine used for evaluation and normalization.
///
/// The machine owns the currently active environment. Continuations and
/// closures preserve the lexical environments needed by suspended
/// computations.
#[derive(Debug)]
struct Machine {
    /// The operation currently being performed.
    control: Control,

    /// The currently active environment.
    environment: Env,

    /// The continuation describing the remaining computation.
    continuation: Kont,
}

impl Machine {
    /// Creates a machine that normalizes the given expression.
    ///
    /// Evaluation starts in the default empty environment, with a
    /// continuation that begins reconstructing the result at depth zero.
    fn new(expression: Expr) -> Self {
        Self {
            control: Control::Eval(expression),
            environment: Env::default(),
            continuation: Kont::Quote(0, Box::new(Kont::Done)),
        }
    }

    /// Runs the machine until the expression has been fully normalized.
    ///
    /// Evaluation and reconstruction are performed by the same machine.
    /// The continuation determines whether the current value must be
    /// applied, quoted, or incorporated into a reconstructed lambda
    /// or neutral application.
    fn run(mut self) -> Expr {
        loop {
            let _debug = format!("{self:?}");

            // Take ownership of the current control, leaving a temporary
            // sentinel behind while the next control is being determined.
            match std::mem::replace(&mut self.control, Control::Done) {
                Control::Eval(expression) => {
                    match expression {
                        Expr::Var(index) => {
                            // Resolve the variable through the active environment.
                            match self.environment.0.get(index).cloned() {
                                Some(Binding::Neutral(level)) => {
                                    // A neutral binding represents an unknown
                                    // variable, so evaluation cannot reduce it.
                                    self.control =
                                        Control::Return(Value::Neutral(Neutral::Var(level)));
                                }

                                Some(Binding::Thunk(closure)) => {
                                    // Force the thunk by switching to its
                                    // original lexical environment.
                                    self.environment = closure.environment;
                                    self.control = Control::Eval(closure.expression);
                                }

                                None => {
                                    // Every variable must have a corresponding
                                    // binding in the active environment.
                                    panic!("unbound variable: {index}");
                                }
                            }
                        }

                        Expr::Lam(body) => {
                            // The continuation determines what this lambda
                            // means in the current computation.
                            match std::mem::replace(&mut self.continuation, Kont::Done) {
                                Kont::Apply(argument, argument_environment, next) => {
                                    // Apply the lambda by binding its argument
                                    // as a thunk at the front of its environment.
                                    self.environment.0.insert(
                                        0,
                                        Binding::Thunk(Closure {
                                            expression: argument,
                                            environment: argument_environment,
                                        }),
                                    );

                                    // Continue evaluating the lambda body.
                                    self.continuation = *next;
                                    self.control = Control::Eval(*body);
                                }

                                Kont::Quote(depth, next) => {
                                    // Introduce a fresh neutral variable so
                                    // the lambda body can be normalized under
                                    // its binder.
                                    self.environment.0.insert(0, Binding::Neutral(depth));

                                    // Once the body returns, rebuild the lambda.
                                    self.continuation = Kont::Lam(depth, next);
                                    self.control = Control::Eval(*body);
                                }

                                Kont::Lam(depth, next) => {
                                    // We are already reconstructing an outer
                                    // lambda, so introduce the next variable
                                    // at the following semantic level.
                                    self.environment.0.insert(0, Binding::Neutral(depth + 1));

                                    // Preserve the outer lambda continuation
                                    // while entering this nested lambda.
                                    self.continuation =
                                        Kont::Lam(depth + 1, Box::new(Kont::Lam(depth, next)));

                                    self.control = Control::Eval(*body);
                                }

                                _ => unreachable!(),
                            }
                        }

                        Expr::App(function, argument) => {
                            // Save the argument and its lexical environment.
                            // It remains unevaluated until the function is
                            // known and actually needs to be applied.
                            let next =
                                std::mem::replace(&mut self.continuation, Kont::Done);

                            self.continuation = Kont::Apply(
                                *argument,
                                self.environment.clone(),
                                Box::new(next),
                            );

                            // Evaluate the function first.
                            self.control = Control::Eval(*function);
                        }
                    }
                }

                Control::Return(value) => {
                    // The returned value is processed by the next
                    // continuation in the chain.
                    match std::mem::replace(&mut self.continuation, Kont::Done) {
                        Kont::Done => {
                            // No further work remains. The normalized
                            // expression is the final result.
                            match value {
                                Value::Normal(expression) => return expression,
                                Value::Neutral(_) => unreachable!(),
                            }
                        }

                        Kont::Apply(argument, argument_environment, next) => {
                            // The function has finished evaluating.
                            self.continuation = *next;

                            match value {
                                Value::Neutral(function) => {
                                    // A neutral function cannot be applied
                                    // yet. Preserve the application as a
                                    // neutral term, keeping its argument lazy.
                                    self.control = Control::Return(Value::Neutral(Neutral::App(
                                        Box::new(function),
                                        Closure {
                                            expression: argument,
                                            environment: argument_environment,
                                        },
                                    )));
                                }

                                Value::Normal(_) => {
                                    // An ordinary lambda is handled directly
                                    // when its Expr::Lam is encountered.
                                    unreachable!();
                                }
                            }
                        }

                        Kont::Quote(depth, next) => {
                            // Convert a semantic neutral value back into
                            // syntax at the current binder depth.
                            match value {
                                Value::Neutral(Neutral::Var(level)) => {
                                    // Convert its semantic level into a
                                    // de Bruijn index.
                                    self.continuation = *next;

                                    self.control = Control::Return(Value::Normal(Expr::Var(
                                        depth - level - 1,
                                    )));
                                }

                                Value::Neutral(Neutral::App(function, argument)) => {
                                    // Normalize the neutral function first.
                                    // The continuation remembers the argument
                                    // so it can be normalized afterward.
                                    self.continuation = Kont::Quote(
                                        depth,
                                        Box::new(Kont::NeutralAppFunction(argument, depth, next)),
                                    );

                                    self.control = Control::Return(Value::Neutral(*function));
                                }

                                Value::Normal(expression) => {
                                    // Already reconstructed syntax needs no
                                    // additional conversion.
                                    self.continuation = *next;

                                    self.control = Control::Return(Value::Normal(expression));
                                }
                            }
                        }

                        Kont::Lam(depth, next) => {
                            // The body of a lambda has finished normalizing.
                            match value {
                                Value::Normal(expression) => {
                                    // Rebuild the lambda around its normal body.
                                    self.continuation = *next;

                                    self.control = Control::Return(Value::Normal(Expr::Lam(
                                        Box::new(expression),
                                    )));
                                }

                                Value::Neutral(neutral) => {
                                    // A neutral body still needs to be
                                    // reconstructed at the current depth.
                                    self.continuation = Kont::Quote(
                                        depth + 1,
                                        Box::new(Kont::Lam(depth, next)),
                                    );

                                    self.control = Control::Return(Value::Neutral(neutral));
                                }
                            }
                        }

                        Kont::NeutralAppFunction(argument, depth, next) => {
                            // The neutral function has now been reconstructed.
                            match value {
                                Value::Normal(function) => {
                                    // Quote the argument next, then rebuild
                                    // the complete neutral application.
                                    self.continuation = Kont::Quote(
                                        depth,
                                        Box::new(Kont::NeutralAppArgument(function, next)),
                                    );

                                    // Evaluate the argument in its own
                                    // lexical environment.
                                    self.environment = argument.environment;
                                    self.control = Control::Eval(argument.expression);
                                }

                                Value::Neutral(_) => {
                                    unreachable!();
                                }
                            }
                        }

                        Kont::NeutralAppArgument(function, next) => {
                            // Both sides of the neutral application have
                            // now been reconstructed in normal form.
                            match value {
                                Value::Normal(argument) => {
                                    self.continuation = *next;

                                    self.control = Control::Return(Value::Normal(Expr::App(
                                        Box::new(function),
                                        Box::new(argument),
                                    )));
                                }

                                Value::Neutral(_) => {
                                    unreachable!();
                                }
                            }
                        }
                    }
                }

                Control::Done => unreachable!(),
            }
        }
    }
}

/// Computes the beta-normal form of an expression.
///
/// Evaluation uses lazy arguments, so unused arguments are never evaluated.
/// Lambda bodies and neutral applications are fully reconstructed before
/// the result is returned.
///
/// The expression must be closed. An unbound variable causes a panic.
pub fn normalize(expression: Expr) -> Expr {
    Machine::new(expression).run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_applied_lambda() {
        let expression = Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(1)))))),
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
        );

        let expected = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(0)))));

        assert_eq!(normalize(expression), expected);
    }

    #[test]
    fn normalize_inside_lambda() {
        let expression = Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
            Box::new(Expr::Var(0)),
        )));

        let expected = Expr::Lam(Box::new(Expr::Var(0)));

        assert_eq!(normalize(expression), expected);
    }

    #[test]
    fn preserve_neutral_application() {
        let expression = Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Var(0)),
            Box::new(Expr::Var(0)),
        )));

        assert_eq!(normalize(expression.clone()), expression);
    }

    #[test]
    fn normalize_nested_lambdas() {
        let expression = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
            Box::new(Expr::Var(1)),
        )))));

        let expected = Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(1)))));

        assert_eq!(normalize(expression), expected);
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

        let expression = Expr::App(
            Box::new(Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(0)))))),
            Box::new(omega),
        );

        let expected = Expr::Lam(Box::new(Expr::Var(0)));

        assert_eq!(normalize(expression), expected);
    }
}
