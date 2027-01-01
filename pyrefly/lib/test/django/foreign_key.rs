/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::test::util::TestEnv;
use crate::testcase;

django_testcase!(
    test_relation_assignment_contracts,
    r#"
from django.db import models

class Author(models.Model): ...
class Reader(models.Model): ...
class SpecialAuthor(Author): ...

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    editor = models.ForeignKey(Author, on_delete=models.CASCADE, null=True)
    owner = models.OneToOneField(Author, on_delete=models.CASCADE)
    authors = models.ManyToManyField(Author)

def update(book: Book) -> None:
    book.author = Author()
    book.author = SpecialAuthor()
    book.editor = Author()
    book.editor = None
    book.author = Reader()  # E: not assignable
    book.author = 123  # E: not assignable
    book.author = None  # E: not assignable
    book.editor = Reader()  # E: not assignable
    book.owner = Reader()  # E: not assignable
    book.owner = None  # E: not assignable
    book.authors = [Author()]  # E: not assignable
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5157
django_testcase!(
    test_foreign_key_keyword_target,
    r#"
from typing import assert_type
from uuid import UUID
from django.db import models
from django.db.models.fields.related_descriptors import RelatedManager

class Author(models.Model):
    class Meta:
        app_label = "testapp"

class Book(models.Model):
    positional = models.ForeignKey("testapp.Author", models.CASCADE, related_name="positional_books")
    author = models.ForeignKey(on_delete=models.CASCADE, to="testapp.Author", related_name="books")
    editor = models.ForeignKey(to=Author, on_delete=models.CASCADE, null=True, related_name="edited_books")
    reviewer = models.ForeignKey(to="Author", on_delete=models.CASCADE, related_name="reviewed_books")
    sequel = models.ForeignKey(to="self", on_delete=models.CASCADE, null=True)

    class Meta:
        app_label = "testapp"

book = Book()
assert_type(book.positional, Author)
assert_type(book.positional_id, int)
assert_type(book.author, Author)
assert_type(book.author_id, int)
assert_type(book.editor, Author | None)
assert_type(book.editor_id, int | None)
assert_type(book.reviewer, Author)
assert_type(book.reviewer_id, int)
assert_type(book.sequel, Book | None)
assert_type(book.sequel_id, int | None)
assert_type(Author().books, RelatedManager[Book])
assert_type(Author().edited_books, RelatedManager[Book])
assert_type(Author().reviewed_books, RelatedManager[Book])
assert_type(book.book_set, RelatedManager[Book])

class Account(models.Model):
    id = models.UUIDField(primary_key=True)

class Profile(models.Model):
    account = models.ForeignKey(to=Account, on_delete=models.CASCADE)

assert_type(Profile().account_id, UUID)
"#,
);

django_testcase!(
    test_one_to_one_keyword_target,
    r#"
from typing import assert_type
from django.db import models

class Author(models.Model): ...

class Profile(models.Model):
    author = models.OneToOneField(to=Author, on_delete=models.CASCADE)

class Draft(models.Model):
    author = models.OneToOneField(to="Author", on_delete=models.CASCADE, null=True)

assert_type(Profile().author, Author)
assert_type(Profile().author_id, int)
assert_type(Draft().author, Author | None)
assert_type(Draft().author_id, int | None)
assert_type(Author().profile, Profile)
assert_type(Author().draft, Draft)
"#,
);

django_testcase!(
    test_foreign_key_basic,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model):
    full_name = models.CharField(max_length=70)

class Article(models.Model):
    reporter = models.ForeignKey(Reporter, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)

class B(Article):
    pass

b = B()

assert_type(b.reporter, Reporter)
assert_type(b.reporter.full_name, str)
assert_type(b.reporter_id, int)
"#,
);

django_testcase!(
    test_foreign_key_nullable,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model): ...

class Article(models.Model):
    reporter = models.ForeignKey(Reporter, null=True, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter | None)
assert_type(article.reporter_id, int | None)
"#,
);

django_testcase!(
    test_foreign_key_string_literal,
    r#"
from typing import assert_type
from django.db import models

class Article(models.Model):
    reporter = models.ForeignKey('Reporter', on_delete=models.CASCADE)

class Reporter(models.Model):
    full_name = models.CharField(max_length=70)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)
"#,
);

fn django_env_with_model_import() -> TestEnv {
    let mut env = django_env();
    env.add(
        "reporter",
        r#"
from django.db import models

class Reporter(models.Model):
    full_name = models.CharField(max_length=70)
"#,
    );
    env
}

testcase!(
    test_foreign_key_string_literal_imported,
    django_env_with_model_import(),
    r#"
from typing import assert_type, TYPE_CHECKING
from django.db import models

if TYPE_CHECKING:
    from .reporter import Reporter

class Article(models.Model):
    reporter = models.ForeignKey('Reporter', on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)
"#,
);

testcase!(
    test_foreign_key_app_label_string_literal,
    django_env_with_model_import(),
    r#"
from typing import assert_type, TYPE_CHECKING
from django.db import models

if TYPE_CHECKING:
    from .reporter import Reporter

class Article(models.Model):
    reporter = models.ForeignKey('news.Reporter', on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)
"#,
);

fn django_env_with_related_apps() -> TestEnv {
    let mut env = django_env().with_django_model_modules(&[
        "authors.models",
        "project.publishers.models",
        "books.models",
    ]);
    env.add("authors", "");
    env.add(
        "authors.models",
        r#"
from django.db import models

class Author(models.Model): ...

class Agent(models.Model):
    favorite = models.ForeignKey("books.Book", on_delete=models.CASCADE, null=True)
"#,
    );
    env.add("project", "");
    env.add("project.publishers", "");
    env.add(
        "project.publishers.models",
        r#"
from django.db import models

class Publisher(models.Model):
    id = models.UUIDField(primary_key=True)
"#,
    );
    env.add("books", "");
    env.add(
        "books.models",
        r#"
from django.db import models
from authors.models import Agent

class Publisher(models.Model): ...

class Book(models.Model):
    agent = models.ForeignKey(Agent, on_delete=models.CASCADE)
    author = models.ForeignKey("authors.Author", on_delete=models.CASCADE)
    publisher = models.ForeignKey(to="publishers.Publisher", on_delete=models.CASCADE, null=True)
"#,
    );
    env
}

testcase!(
    test_foreign_key_configured_app_label,
    django_env_with_related_apps(),
    r#"
from typing import assert_type
from uuid import UUID
from django.db.models.fields.related_descriptors import RelatedManager
from authors.models import Agent, Author
from books.models import Book
from project.publishers.models import Publisher

book = Book()
assert_type(book.agent, Agent)
assert_type(book.agent.favorite, Book | None)
assert_type(book.agent.favorite_id, int | None)
assert_type(book.author, Author)
assert_type(book.author_id, int)
assert_type(book.publisher, Publisher | None)
assert_type(book.publisher_id, UUID | None)
assert_type(Author().book_set, RelatedManager[Book])
"#,
);

django_testcase!(
    test_foreign_key_unresolved_target,
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    author = models.ForeignKey("authors.Author", on_delete=models.CASCADE)
    cover = models.OneToOneField("Cover", on_delete=models.CASCADE, null=True)

assert_type(Book().author, Any)
assert_type(Book().author_id, Any)
assert_type(Book().cover_id, Any)
"#,
);

testcase!(
    test_foreign_key_module_alias,
    django_env_with_model_import(),
    r#"
from typing import assert_type
from django.db import models
import reporter as reporter_models

class Article(models.Model):
    reporter = models.ForeignKey(reporter_models.Reporter, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, reporter_models.Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)
"#,
);

django_testcase!(
    test_foreign_key_self_reference,
    r#"
from typing import assert_type

from django.db import models

class Person(models.Model):
    name = models.CharField(max_length=100)
    parent = models.ForeignKey('self', null=True, on_delete=models.CASCADE)

person = Person()
assert_type(person.parent, Person | None)
assert_type(person.parent_id, int | None)
if person.parent:
    assert_type(person.parent.name, str)
"#,
);

django_testcase!(
    test_foreign_key_custom_pk,
    r#"
from typing import assert_type
from uuid import UUID

from django.db import models

class Reporter(models.Model):
    uuid = models.UUIDField(primary_key=True)
    full_name = models.CharField(max_length=70)

class Reporter2(models.Model):
    pass

class Article(models.Model):
    reporter = models.ForeignKey(Reporter, on_delete=models.CASCADE)

class B(Article):
    pass

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter_id, UUID)

b = B()
assert_type(b.reporter, Reporter)
assert_type(b.reporter_id, UUID)
"#,
);

django_testcase!(
    test_one_to_one_field_id,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model):
    full_name = models.CharField(max_length=70)

class Article(models.Model):
    reporter = models.OneToOneField(Reporter, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter.full_name, str)
assert_type(article.reporter_id, int)
"#,
);

django_testcase!(
    test_one_to_one_field_nullable_id,
    r#"
from typing import assert_type

from django.db import models

class Reporter(models.Model): ...

class Article(models.Model):
    reporter = models.OneToOneField(Reporter, null=True, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter | None)
assert_type(article.reporter_id, int | None)
"#,
);

django_testcase!(
    test_one_to_one_field_custom_pk,
    r#"
from typing import assert_type
from uuid import UUID

from django.db import models

class Reporter(models.Model):
    uuid = models.UUIDField(primary_key=True)

class Article(models.Model):
    reporter = models.OneToOneField(Reporter, on_delete=models.CASCADE)

article = Article()
assert_type(article.reporter, Reporter)
assert_type(article.reporter_id, UUID)
"#,
);

django_testcase!(
    test_foreign_key_in_function,
    r#"
from django.db import models

def test_through_db_table_mutually_exclusive(self):
    class Child(models.Model):
        pass

    class Through(models.Model):
        referred = models.ForeignKey(Child, on_delete=models.CASCADE)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5796
django_testcase!(
    test_foreign_key_to_field,
    r#"
from typing import Any, Final, Literal, assert_type
from uuid import UUID

from django.db import models
from django.db.models.fields.files import FieldFile

SLUG_FIELD: Final = "slug"
dynamic_field: str = "slug"

class SlugBase(models.Model):
    inherited_slug = models.CharField(max_length=20, unique=True)

    class Meta:
        abstract = True

class Slugged(SlugBase):
    slug = models.CharField(max_length=20, unique=True)
    code = models.UUIDField(unique=True)
    kind = models.CharField(max_length=1, unique=True, choices=(("A", "Alpha"), ("B", "Beta")))
    doc = models.FileField(unique=True)
    optional_slug = models.CharField(max_length=20, unique=True, null=True)

class Book(models.Model):
    slugged = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="slug")
    nullable_slugged = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="slug", null=True)
    coded = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="code")
    kinded = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="kind")
    documented = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="doc")
    inherited = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="inherited_slug")
    opt_target = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="optional_slug")
    positional = models.ForeignKey(Slugged, models.CASCADE, None, None, None, False, "slug")
    explicit_none = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field=None)
    explicit_id = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="id")
    final_const = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field=SLUG_FIELD)
    dynamic = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field=dynamic_field)
    missing = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="does_not_exist")
    forward = models.ForeignKey("Later", on_delete=models.CASCADE, to_field="tag")
    one_to_one = models.OneToOneField(Slugged, on_delete=models.CASCADE, to_field="slug")
    one_to_one_pos = models.OneToOneField(Slugged, models.CASCADE, "code")
    one_to_one_null = models.OneToOneField(Slugged, on_delete=models.CASCADE, to_field="slug", null=True)

class Later(models.Model):
    tag = models.CharField(max_length=20, unique=True)

class SubBook(Book):
    pass

def f(book: Book, sub: SubBook) -> None:
    assert_type(book.slugged, Slugged)
    assert_type(book.slugged_id, str)
    assert_type(sub.slugged_id, str)
    assert_type(book.nullable_slugged, Slugged | None)
    assert_type(book.nullable_slugged_id, str | None)
    assert_type(book.coded_id, UUID)
    assert_type(book.kinded_id, Literal["A", "B"])
    assert_type(Slugged().doc, FieldFile)
    assert_type(book.documented_id, Any)
    assert_type(book.inherited_id, str)
    assert_type(book.opt_target_id, str | None)
    assert_type(book.positional_id, str)
    assert_type(book.explicit_none_id, int)
    assert_type(book.explicit_id_id, int)
    assert_type(book.final_const_id, str)
    assert_type(book.dynamic_id, Any)
    assert_type(book.missing_id, Any)
    assert_type(book.forward_id, str)
    assert_type(book.one_to_one, Slugged)
    assert_type(book.one_to_one_id, str)
    assert_type(book.one_to_one_pos_id, UUID)
    assert_type(book.one_to_one_null_id, str | None)

    book.slugged_id = "abc"
    book.slugged_id = 123  # E: `Literal[123]` is not assignable to attribute `slugged_id` with type `str`
"#,
);

django_testcase!(
    test_foreign_key_to_field_self_chained_and_cyclic,
    r#"
from typing import Any, assert_type

from django.db import models

class Node(models.Model):
    slug = models.CharField(max_length=20, unique=True)
    parent = models.ForeignKey("self", on_delete=models.CASCADE, null=True, to_field="slug")
    by_id = models.ForeignKey("self", on_delete=models.CASCADE, null=True, to_field="id")

class Country(models.Model):
    code = models.CharField(max_length=2, unique=True)

class Region(models.Model):
    country = models.OneToOneField(Country, on_delete=models.CASCADE, to_field="code")

class City(models.Model):
    region = models.ForeignKey(Region, on_delete=models.CASCADE, to_field="country")

class SelfCycle(models.Model):
    loop = models.ForeignKey("self", on_delete=models.CASCADE, null=True, to_field="loop")

class CycleA(models.Model):
    b = models.OneToOneField("CycleB", on_delete=models.CASCADE, to_field="a")

class CycleB(models.Model):
    a = models.OneToOneField(CycleA, on_delete=models.CASCADE, to_field="b")

assert_type(Node().parent_id, str | None)
assert_type(Node().by_id_id, int | None)
assert_type(Region().country_id, str)
assert_type(City().region_id, str)
assert_type(SelfCycle().loop_id, Any)
assert_type(CycleA().b_id, Any)
assert_type(CycleB().a_id, Any)
"#,
);

fn django_env_with_slugged_model() -> TestEnv {
    let mut env = django_env();
    env.add(
        "slugged",
        r#"
from django.db import models

class Slugged(models.Model):
    slug = models.CharField(max_length=20, unique=True)
"#,
    );
    env
}

testcase!(
    test_foreign_key_to_field_cross_module,
    django_env_with_slugged_model(),
    r#"
from typing import assert_type
from django.db import models
from slugged import Slugged

class Book(models.Model):
    slugged = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="slug")

assert_type(Book().slugged, Slugged)
assert_type(Book().slugged_id, str)
"#,
);
