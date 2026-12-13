/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use dupe::Dupe;
use pyrefly_build::handle::Handle;
use pyrefly_config::error_kind::ErrorKind;
use pyrefly_config::finder::ConfigFinder;
use pyrefly_python::module_name::ModuleName;
use pyrefly_python::module_path::ModulePath;
use pyrefly_util::arc_id::ArcId;
use pyrefly_util::thread_pool::ThreadCount;

use crate::state::load::FileContents;
use crate::state::require::Require;
use crate::state::state::State;
use crate::test::django::util::django_env;
use crate::test::util::TestEnv;
use crate::testcase;

fn auth_env(settings: &str) -> TestEnv {
    let mut env = django_env().with_django_settings_module("settings");
    env.add("settings", settings);
    env.add("accounts", "");
    env.add(
        "accounts.models",
        r#"
from django.contrib.auth.models import AbstractUser
from django.db import models

class User(AbstractUser):
    my_label = models.TextField()
"#,
    );
    env
}

testcase!(
    test_django_auth_user_model,
    auth_env("AUTH_USER_MODEL = 'accounts.User'"),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model, get_user_model as aliased_get_user_model
from django.contrib.auth.models import AnonymousUser
from django.http import HttpRequest
from accounts.models import User

assert_type(get_user_model(), type[User])
assert_type(aliased_get_user_model(), type[User])
assert_type(get_user_model()().my_label, str)
get_user_model(1)  # E: Expected 0 positional arguments, got 1

def check_request(request: HttpRequest) -> str:
    assert_type(request.user, User | AnonymousUser)
    assert request.user.is_authenticated is True
    assert_type(request.user, User)
    return request.user.my_label

def check_anonymous(request: HttpRequest) -> None:
    if request.user.is_anonymous is True:
        assert_type(request.user, AnonymousUser)
    else:
        assert_type(request.user, User)

class CustomRequest(HttpRequest):
    user: User  # E: overrides parent class `HttpRequest` in an inconsistent manner

def check_override(request: CustomRequest) -> None:
    assert_type(request.user, User)

class InheritedRequest(HttpRequest):
    pass

def check_inherited(request: InheritedRequest) -> None:
    assert_type(request.user, User | AnonymousUser)
"#,
);

testcase!(
    test_django_auth_default_user,
    auth_env(""),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser, User
from django.http import HttpRequest

assert_type(get_user_model(), type[User])
def check(request: HttpRequest) -> None:
    assert_type(request.user, User | AnonymousUser)
"#,
);

testcase!(
    test_django_auth_without_settings,
    django_env(),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AbstractBaseUser, AnonymousUser
from django.http import HttpRequest

assert_type(get_user_model(), type[AbstractBaseUser])
def check(request: HttpRequest) -> None:
    assert_type(request.user, AbstractBaseUser | AnonymousUser)
"#,
);

#[test]
fn test_django_auth_invalid_settings() -> anyhow::Result<()> {
    for settings in [
        "AUTH_USER_MODEL = 'missing.User'",
        "AUTH_USER_MODEL = 'accounts.Missing'",
        "AUTH_USER_MODEL = 'accounts.User.Extra'",
        "AUTH_USER_MODEL = 'User'",
        "AUTH_USER_MODEL = 42",
        "def user_model() -> str: return 'accounts.User'\nAUTH_USER_MODEL = user_model()",
    ] {
        let mut env = auth_env(settings);
        env.add(
            "main",
            r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AbstractBaseUser, AnonymousUser
from django.http import HttpRequest

assert_type(get_user_model(), type[AbstractBaseUser])
def check(request: HttpRequest) -> None:
    assert_type(request.user, AbstractBaseUser | AnonymousUser)
"#,
        );
        let (state, handles) = env.to_state();
        let main = handles("main");
        state
            .transaction()
            .get_errors([&main])
            .check_against_expectations()?;
    }
    Ok(())
}

testcase!(
    test_django_auth_missing_settings,
    django_env().with_django_settings_module("missing_settings"),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AbstractBaseUser

assert_type(get_user_model(), type[AbstractBaseUser])
"#,
);

fn nested_auth_env() -> TestEnv {
    let mut env = django_env()
        .with_django_settings_module("settings")
        .with_django_model_modules(&["project.accounts.models"]);
    env.add("settings", "from base_settings import AUTH_USER_MODEL");
    env.add("base_settings", "AUTH_USER_MODEL = 'accounts.User'");
    env.add("project", "");
    env.add("project.accounts", "");
    env.add(
        "project.accounts.models",
        "from django.contrib.auth.models import AbstractUser\nclass User(AbstractUser): pass",
    );
    env
}

testcase!(
    test_django_auth_nested_app,
    nested_auth_env(),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.http import HttpRequest
from project.accounts.models import User

assert_type(get_user_model(), type[User])
def check(request: HttpRequest) -> None:
    assert_type(request.user, User | AnonymousUser)
"#,
);

fn installed_apps_auth_env() -> TestEnv {
    let mut env = django_env().with_django_settings_module("settings");
    env.add(
        "settings",
        r#"
INSTALLED_APPS = ["project.accounts.apps.AccountsConfig"]
AUTH_USER_MODEL = "custom_accounts.User"
"#,
    );
    env.add("project", "");
    env.add("project.accounts", "");
    env.add(
        "project.accounts.apps",
        r#"
from django.apps import AppConfig

class AccountsConfig(AppConfig):
    name = "project.accounts"
    label = "custom_accounts"
"#,
    );
    env.add(
        "project.accounts.models",
        "from django.contrib.auth.models import AbstractUser\nclass User(AbstractUser): pass",
    );
    env
}

testcase!(
    test_django_auth_nested_app_from_installed_apps,
    installed_apps_auth_env(),
    r#"
from typing import assert_type
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.http import HttpRequest
from project.accounts.models import User

assert_type(get_user_model(), type[User])
def check(request: HttpRequest) -> None:
    assert_type(request.user, User | AnonymousUser)
"#,
);

#[test]
fn test_django_auth_incremental() {
    let mut env = auth_env("AUTH_USER_MODEL = 'accounts.User'");
    env.add("other_settings", "AUTH_USER_MODEL = 'auth.User'");
    env.add(
        "main",
        r#"
from django.contrib.auth import get_user_model
from django.http import HttpRequest

def check(request: HttpRequest) -> None:
    assert request.user.is_authenticated is True
    request.user.my_label

get_user_model()().my_label
"#,
    );
    let configured = env.config();
    let mut unconfigured = (*configured).clone();
    unconfigured.django_settings_module = None;
    let mut other_settings = (*configured).clone();
    other_settings.django_settings_module = Some(ModuleName::from_str("other_settings"));
    let configs = [
        ArcId::new(unconfigured),
        configured,
        ArcId::new(other_settings),
    ];
    let selected = Arc::new(AtomicUsize::new(0));
    let selected_for_finder = selected.clone();
    let finder = ConfigFinder::new_custom(
        Box::new(move |_, _| {
            Ok(Some(
                configs[selected_for_finder.load(Ordering::SeqCst)].dupe(),
            ))
        }),
        Box::new(|_| unreachable!("The test supplies configurations before file lookup.")),
        Box::new(|_, _| unreachable!("The test supplies configurations before file lookup.")),
        Box::new(|config, _| config),
        Box::new(|| {}),
    );
    let state = State::new(finder, ThreadCount::Inline);
    let main = Handle::new(
        ModuleName::from_str("main"),
        ModulePath::memory(PathBuf::from("main.py")),
        env.sys_info(),
    );
    for (iteration, (config, setting, expected)) in [
        (0, None, 2),
        (1, None, 0),
        (2, None, 2),
        (1, None, 0),
        (1, Some("auth.User"), 2),
        (1, Some("accounts.User"), 0),
        (0, None, 2),
    ]
    .into_iter()
    .enumerate()
    {
        selected.store(config, Ordering::SeqCst);
        let mut transaction = state.new_committable_transaction(Require::Exports, None);
        if iteration == 0 {
            transaction.as_mut().set_memory(env.get_memory());
        } else {
            transaction.as_mut().invalidate_config();
        }
        if let Some(setting) = setting {
            transaction.as_mut().set_memory(vec![(
                PathBuf::from("settings.py"),
                Some(Arc::new(FileContents::from_source(format!(
                    "AUTH_USER_MODEL = '{setting}'"
                )))),
            )]);
        }
        transaction
            .as_mut()
            .run(&[main.dupe()], Require::Everything, None);
        let errors = transaction
            .as_ref()
            .get_errors([&main])
            .collect_display_errors();
        assert_eq!(errors.len(), expected, "iteration {iteration}: {errors:?}");
        for error in errors {
            assert_eq!(error.error_kind(), ErrorKind::MissingAttribute);
        }
        state.commit_transaction(transaction, None);
    }
}
