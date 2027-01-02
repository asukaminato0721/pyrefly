/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::testcase;

django_testcase!(
    test_annotate_adds_keyword_attributes_to_rows,
    r#"
from typing import assert_type

from django.db import models
from django.db.models.query import QuerySet

class Article(models.Model):
    title = models.CharField(max_length=100)

annotated = Article.objects.annotate(extra_title=models.F("title"))
plain_queryset: QuerySet[Article, Article] = annotated
assert_type(annotated.create(title="plain"), Article)

article = annotated[0]
plain_article: Article = article
assert_type(article.title, str)
assert_type(article.extra_title, str)
Article().extra_title  # E: Object of class `Article` has no attribute `extra_title`

filtered = annotated.filter(title="kept")[0]
assert_type(filtered.extra_title, str)

for chained in annotated.annotate(second_title=models.F("title")):
    assert_type(chained.extra_title, str)
    assert_type(chained.second_title, str)

for values_row in Article.objects.values("title").annotate(extra_title=models.F("title")):
    values_row.extra_title  # E: Object of class `dict` has no attribute `extra_title`
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5677
django_testcase!(
    test_annotate_attributes_survive_generic_calls,
    r#"
from typing import assert_type

from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=100)

annotated = Article.objects.annotate(extra=models.F("title"))

for a in annotated:
    assert_type(a.extra, str)
for b in annotated.only("title"):
    assert_type(b.extra, str)
for c in annotated.iterator():
    assert_type(c.extra, str)
assert_type(next(annotated.iterator()).extra, str)
for d in [annotated.get()]:
    assert_type(d.extra, str)
first = annotated.first()
if first is not None:
    assert_type(first.extra, str)

def returned():
    return Article.objects.annotate(extra=models.F("title"))

for e in returned():
    assert_type(e.extra, str)
"#,
);

django_testcase!(
    test_many_chained_annotate_calls,
    r#"
from typing import assert_type

from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=100)

qs = Article.objects.annotate(a0=models.F("title"))
qs = qs.annotate(a1=models.F("title")).filter(title="x")
qs = qs.annotate(a2=models.F("title")).only("title")
qs = qs.annotate(a3=models.F("title")).exclude(title="y")
qs = qs.annotate(a4=models.F("title")).order_by("title")
qs = qs.annotate(a5=models.F("title")).distinct()
qs = qs.annotate(a6=models.F("title")).all()
qs = qs.annotate(a7=models.F("title"))

row = qs.get()
plain_row: Article = row
assert_type(row.title, str)
assert_type(row.a0, str)
assert_type(row.a7, str)
row.missing  # E: Object of class `Article` has no attribute `missing`
"#,
);

django_testcase!(
    test_annotate_preserves_member_types,
    r#"
from typing import assert_type

from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=100)

    def total(self) -> int:
        return 0

    @property
    def headline(self) -> str:
        return self.title

row = Article.objects.annotate(total=models.Count("id"), headline=models.F("title")).get()
assert_type(row.total(), int)
assert_type(row.headline, str)
"#,
);

django_testcase!(
    test_annotate_mixed_generic_inputs,
    r#"
from typing import assert_type

from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=100)

def pick_right[T](left: T, right: T) -> T:
    return right

def identity[T](value: T) -> T:
    return value

annotated = Article.objects.annotate(extra=models.Value(1)).get()
plain = Article.objects.get()
assert_type(identity(annotated).extra, int)
pick_right(annotated, plain).extra  # E: Object of class `Article` has no attribute `extra`
pick_right(plain, annotated).extra  # E: Object of class `Article` has no attribute `extra`
"#,
);

django_testcase!(
    test_annotate_does_not_make_row_callable,
    r#"
from typing import assert_type

from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=100)

row = Article.objects.annotate(__call__=models.Value(1)).get()
assert_type(row.__call__, int)
row()  # E: Expected a callable, got `Article`
"#,
);

django_testcase!(
    test_annotate_mixed_custom_queryset_inputs,
    r#"
from typing import assert_type

from django.db import models

class ArticleQuerySet(models.QuerySet["Article"]): ...

class Article(models.Model):
    title = models.CharField(max_length=100)

def pick_right[T](left: T, right: T) -> T:
    return right

def check(qs: ArticleQuerySet) -> None:
    annotated = qs.annotate(extra=models.Value(1))
    assert_type(annotated.get().extra, int)
    pick_right(annotated, qs).get().extra  # E: Object of class `Article` has no attribute `extra`
    pick_right(qs, annotated).get().extra  # E: Object of class `Article` has no attribute `extra`
"#,
);

django_testcase!(
    test_annotate_expression_types,
    r#"
from decimal import Decimal
from typing import Any, assert_type

from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE, related_name="books")
    price = models.DecimalField(max_digits=8, decimal_places=2)

has_books = models.Exists(Book.objects.filter(author=models.OuterRef("pk")))
total = models.Sum("books__price")
total_int = models.Sum("books__price", output_field=models.IntegerField())

for author in Author.objects.annotate(
    n_books=models.Count("books"),
    has_books=has_books,
    total=total,
    total_int=total_int,
    name_copy=models.F("name"),
    constant=models.Value(1),
    unknown=models.Func("name"),
):
    assert_type(author.n_books, int)
    assert_type(author.has_books, bool)
    assert_type(author.total, Decimal | None)
    assert_type(author.total_int, int | None)
    assert_type(author.name_copy, str)
    assert_type(author.constant, int)
    assert_type(author.unknown, Any)
    author.n_books + "x"  # E: `+` is not supported between `int` and `Literal['x']`

for book in Book.objects.annotate(
    author_key=models.F("author"),
    price_copy=models.F("price"),
    total=models.Sum(models.F("price")),
    total_default=models.Sum("price", default=Decimal(0)),
    total_output=models.Sum("price", output_field=models.IntegerField(), default=0),
    text=models.Value(1, output_field=models.CharField()),
):
    assert_type(book.author_key, int)
    assert_type(book.price_copy, Decimal)
    assert_type(book.total, Decimal | None)
    assert_type(book.total_default, Decimal)
    assert_type(book.total_output, int)
    assert_type(book.text, str)
"#,
);

django_testcase!(
    test_annotate_output_fields_and_unknown_expressions,
    r#"
from typing import Any, assert_type

from django.db import models
from django.db.models.functions import Cast, Coalesce, Concat, Length

class Article(models.Model):
    title = models.CharField(max_length=100)
    number = models.IntegerField(null=True)

def count() -> models.Count:
    return models.Count("pk")

for article in Article.objects.annotate(
    length=Length("title"),
    text=Cast("pk", models.CharField()),
    wrapped=models.ExpressionWrapper(models.F("pk"), models.IntegerField()),
    n=count(),
    smallest=models.Min("number"),
    largest=models.Max("number", default=0),
    nullable=models.F(name="number"),
    literal=models.Value(value="hello"),
    unsupported=models.Value(object()),
    unsupported_expression=models.Value(models.F("title")),
    unresolved=models.F("missing"),
    nullable_default=models.Sum("number", default=models.Value(None)),
    coalesced=Coalesce("number", models.Value(0)),
    concatenated=Concat("number", models.Value(""), output_field=models.CharField()),
):
    assert_type(article.length, int)
    assert_type(article.text, str)
    assert_type(article.wrapped, int)
    assert_type(article.n, int)
    assert_type(article.smallest, int | None)
    assert_type(article.largest, int)
    assert_type(article.nullable, int | None)
    assert_type(article.literal, str)
    assert_type(article.unsupported, Any)
    assert_type(article.unsupported_expression, Any)
    assert_type(article.unresolved, Any)
    assert_type(article.nullable_default, int | None)
    assert_type(article.coalesced, int)
    assert_type(article.concatenated, str)
"#,
);

django_testcase!(
    test_annotate_sql_null_and_numeric_aggregates,
    r#"
from decimal import Decimal
from typing import assert_type
from django.db import models
from django.db.models.functions import Cast, Length

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    title = models.CharField(max_length=100)
    subtitle = models.CharField(max_length=100, null=True)
    author = models.ForeignKey(Author, on_delete=models.CASCADE, null=True, related_name="books")
    pages = models.IntegerField()
    in_print = models.BooleanField()
    price = models.DecimalField(max_digits=8, decimal_places=2)

length = Length("subtitle")
for book in Book.objects.annotate(
    length=length,
    title_length=Length("title"),
    cast_subtitle=Cast("subtitle", models.IntegerField()),
    author_length=Length("author__name"),
    in_print_count=models.Sum("in_print"),
    in_print_default=models.Sum("in_print", default=0),
    mean_pages=models.Avg("pages"),
    mean_price=models.Avg("price"),
    mean_default=models.Avg("pages", default=0),
    mean_output=models.Avg("pages", output_field=models.DecimalField()),
    case=models.Case(models.When(in_print=True, then=models.Value(1))),
    case_default=models.Case(models.When(in_print=True, then=models.Value(1)), default=0),
    case_nullable=models.Case(models.When(in_print=True, then="subtitle"), default=models.Value("fallback")),
    case_output=models.Case(models.When(in_print=True, then=models.Value(1)), output_field=models.IntegerField()),
):
    assert_type(book.length, int | None)
    assert_type(book.title_length, int)
    assert_type(book.cast_subtitle, int | None)
    assert_type(book.author_length, int | None)
    assert_type(book.in_print_count, int | None)
    assert_type(book.in_print_default, int)
    assert_type(book.mean_pages, float | None)
    assert_type(book.mean_price, Decimal | None)
    assert_type(book.mean_default, float)
    assert_type(book.mean_output, Decimal | None)
    assert_type(book.case, int | None)
    assert_type(book.case_default, int)
    assert_type(book.case_nullable, str | None)
    assert_type(book.case_output, int | None)

for author in Author.objects.annotate(length=Length("books__title")):
    assert_type(author.length, int | None)
"#,
);

django_testcase!(
    test_annotate_expression_subclasses,
    r#"
from typing import assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=100)
    in_print = models.BooleanField()

class FieldReference(models.F):
    pass

class LiteralValue(models.Value):
    pass

class Total(models.Sum):
    pass

for book in Book.objects.annotate(
    title_copy=FieldReference("title"),
    literal=LiteralValue("hello"),
    total=Total("in_print"),
):
    assert_type(book.title_copy, str)
    assert_type(book.literal, str)
    assert_type(book.total, int | None)
"#,
);

django_testcase!(
    test_annotate_aliases_and_transforms,
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=100)
    pages = models.IntegerField()

for book in Book.objects.annotate(n=models.Count("*")).annotate(copy=models.F("n")):
    assert_type(book.copy, int)
for book in Book.objects.annotate(n=models.Count("*"), copy=models.F("n")):
    assert_type(book.copy, int)
for book in Book.objects.annotate(transformed=models.F("title__custom_transform")):
    assert_type(book.transformed, Any)
"#,
);

testcase!(
    test_annotate_cross_module_reverse_lookup,
    {
        let mut env = django_env();
        env.add(
            "recipients",
            r#"
from django.db import models
class Recipient(models.Model):
    pass
"#,
        );
        env.add(
            "streams",
            r#"
from django.db import models
from recipients import Recipient
class Subscription(models.Model):
    recipient = models.ForeignKey(Recipient, on_delete=models.CASCADE)
"#,
        );
        env
    },
    r#"
from typing import assert_type
from django.db import models
from recipients import Recipient
from streams import Subscription

class Message(models.Model):
    recipient = models.ForeignKey(Recipient, on_delete=models.CASCADE)

for message in Message.objects.annotate(count=models.Count("recipient__subscription")):
    assert_type(message.count, int)
"#,
);

// Recent django-stubs name each field's type parameters differently and give them defaults.
// `ScoreField` also reverses their order, so only `Field`'s second argument is its read type.
django_testcase!(
    test_annotate_output_field_read_type_from_field_base,
    r#"
from typing import Generic, TypeVar, assert_type

from django.db import models

_ST_Score_contra = TypeVar("_ST_Score_contra", contravariant=True, default=int)
_GT_Score_co = TypeVar("_GT_Score_co", covariant=True, default=str)

class ScoreField(
    models.IntegerField[_ST_Score_contra, _GT_Score_co],
    Generic[_GT_Score_co, _ST_Score_contra],
): ...

class Tally(models.Aggregate):
    function = "COUNT"
    output_field = ScoreField()

# `Count` declares `output_field: ClassVar[IntegerField]`. An override without its own annotation
# takes that declared type, so a `Count` subclass reads as an integer whatever field it assigns.
class ScoreCount(models.Count):
    output_field = ScoreField()

class Book(models.Model):
    pages = models.IntegerField()

for book in Book.objects.annotate(
    wrapped=models.ExpressionWrapper(models.F("pages"), output_field=ScoreField()),
    tally=Tally("pk"),
    score_count=ScoreCount("pk"),
):
    assert_type(book.wrapped, str)
    assert_type(book.tally, str | None)
    assert_type(book.score_count, int)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5811
django_testcase!(
    test_annotate_field_conflict,
    r#"
from typing import assert_type

from django.db import models
from django.db.models import F, Value

class Author(models.Model):
    name = models.CharField(max_length=100)

class Profile(models.Model):
    bio = models.TextField()

class Tag(models.Model):
    label = models.CharField(max_length=50)

class Article(models.Model):
    title = models.CharField(max_length=100)
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    profile = models.OneToOneField(Profile, on_delete=models.CASCADE)
    tags = models.ManyToManyField(Tag)

Article.objects.annotate(title=Value("x"))  # E: Annotation `title` conflicts with a field on model `Article`
Article.objects.annotate(id=Value(1))  # E: Annotation `id` conflicts with a field on model `Article`
Article.objects.annotate(author=Value(1))  # E: Annotation `author` conflicts with a field on model `Article`
Article.objects.annotate(author_id=Value(1))  # E: Annotation `author_id` conflicts with a field on model `Article`
Article.objects.annotate(profile=Value(1))  # E: Annotation `profile` conflicts with a field on model `Article`
Article.objects.annotate(profile_id=Value(1))  # E: Annotation `profile_id` conflicts with a field on model `Article`
Article.objects.annotate(tags=Value(1))  # E: Annotation `tags` conflicts with a field on model `Article`

# Accepted or not a ValueError at annotate() time
Article.objects.annotate(pk=Value(1))
Article.objects.annotate(title_id=Value(1))
Article.objects.annotate(tags_id=Value(1))
Author.objects.annotate(article_set=Value(1))

# Non-model rows (values / values_list) do not conflict with model fields
Article.objects.values("author").annotate(title=models.Count("id"))
Article.objects.values_list("author").annotate(title=models.Count("id"))

# QuerySet methods and related managers preserve the model row
Article.objects.filter(title="a").annotate(title=Value("x"))  # E: Annotation `title` conflicts with a field on model `Article`
Article.objects.only("title").annotate(author=Value(1))  # E: Annotation `author` conflicts with a field on model `Article`
Author().article_set.annotate(title=Value("x"))  # E: Annotation `title` conflicts with a field on model `Article`

# Conflicting annotations do not clobber the model field or block valid annotations
mixed = Article.objects.annotate(
    title=Value(1),  # E: Annotation `title` conflicts with a field on model `Article`
    title_copy=F("title"),
    extra=Value(42),
).get()
assert_type(mixed.title, str)
assert_type(mixed.title_copy, str)
assert_type(mixed.extra, int)

# Re-annotating a prior annotation is allowed
reannotated = Article.objects.annotate(extra=Value(1)).annotate(extra=Value("x")).get()
assert_type(reannotated.extra, str)
"#,
);

django_testcase!(
    test_annotate_field_conflict_custom_pk_inheritance_and_subclasses,
    r#"
from typing import ClassVar, Self

from django.db import models
from django.db.models import Value

class CustomField(models.Field): ...
class CustomForeignKey(models.ForeignKey): ...

class Author(models.Model):
    name = models.CharField(max_length=100)

class CustomPkModel(models.Model):
    uuid = models.UUIDField(primary_key=True)
    title = models.CharField(max_length=100)

class CustomPkChild(CustomPkModel):
    pass

class ExplicitIdPkModel(models.Model):
    id = models.UUIDField(primary_key=True)

class AbstractBase(models.Model):
    created = models.DateTimeField()
    author = CustomForeignKey(Author, on_delete=models.CASCADE)
    custom = CustomField()
    status = models.CharField(max_length=1, choices=(("a", "A"), ("b", "B")))

    class Meta:
        abstract = True

class ConcreteChild(AbstractBase):
    plain_attr: ClassVar[int] = 1
    non_field: str = "ok"

    def helper(self) -> int:
        return 0

    @property
    def computed(self) -> str:
        return ""

class ArticleQuerySet(models.QuerySet[CustomPkModel]):
    def with_bad(self) -> Self:
        return self.annotate(title=Value("x"))  # E: Annotation `title` conflicts with a field on model `CustomPkModel`

    def with_good(self) -> Self:
        return self.annotate(extra=Value("x"))

# Custom primary key suppresses auto-generated `id`
CustomPkModel.objects.annotate(id=Value(1))
CustomPkModel.objects.annotate(pk=Value(1))
CustomPkModel.objects.annotate(uuid=Value("x"))  # E: Annotation `uuid` conflicts with a field on model `CustomPkModel`
CustomPkChild.objects.annotate(id=Value(1))
CustomPkChild.objects.annotate(uuid=Value("x"))  # E: Annotation `uuid` conflicts with a field on model `CustomPkChild`
CustomPkChild.objects.annotate(title=Value("x"))  # E: Annotation `title` conflicts with a field on model `CustomPkChild`
ExplicitIdPkModel.objects.annotate(id=Value("x"))  # E: Annotation `id` conflicts with a field on model `ExplicitIdPkModel`

# Inherited fields, custom Field/ForeignKey subclasses, and non-field members
ConcreteChild.objects.annotate(created=Value(1))  # E: Annotation `created` conflicts with a field on model `ConcreteChild`
ConcreteChild.objects.annotate(author=Value(1))  # E: Annotation `author` conflicts with a field on model `ConcreteChild`
ConcreteChild.objects.annotate(author_id=Value(1))  # E: Annotation `author_id` conflicts with a field on model `ConcreteChild`
ConcreteChild.objects.annotate(custom=Value(1))  # E: Annotation `custom` conflicts with a field on model `ConcreteChild`
ConcreteChild.objects.annotate(status=Value(1))  # E: Annotation `status` conflicts with a field on model `ConcreteChild`
ConcreteChild.objects.annotate(
    plain_attr=Value(1),
    non_field=Value(1),
    helper=Value(1),
    computed=Value(1),
    objects=Value(1),
    get_status_display=Value(1),
)
"#,
);

django_testcase!(
    test_annotate_field_conflict_suppression_and_location,
    r#"
from django.db import models
from django.db.models import Value

class Article(models.Model):
    title = models.CharField(max_length=100)

# Error is reported at the keyword, not on the outer call or closing line of a multiline value.
Article.objects.annotate(
    title=models.Case(  # E: Annotation `title` conflicts with a field on model `Article`
        models.When(title="a", then=Value("b")),
        default=Value("c"),
    ),
)

# Suppressible by both the specific error kind and its parent `bad-keyword-argument`.
Article.objects.annotate(
    title=Value("x"),  # pyrefly: ignore[bad-keyword-argument-django-annotate]
)
Article.objects.annotate(
    title=Value("x"),  # pyrefly: ignore[bad-keyword-argument]
)
"#,
);

django_testcase!(
    test_annotate_reference_reverse_relations_and_non_fields,
    r#"
from typing import Any, ClassVar, Final, assert_type
from django.contrib.auth.models import Permission, User
from django.contrib.contenttypes.models import ContentType
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=10)

class Tag(models.Model):
    label = models.CharField(max_length=10)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE, related_name="books")
    tags = models.ManyToManyField(Tag, related_name="tagged_books", related_query_name="tagged_book")
    title = models.CharField(max_length=10)
    draft_label: str = "draft"
    note: str
    KIND = "book"
    MAX_LEN: ClassVar[int] = 10
    VERSION: Final[int] = 1

    @property
    def label(self) -> str:
        return self.title

    def helper(self) -> str:
        self.runtime_attr = "runtime"
        self.runtime_field = models.CharField(max_length=10)  # type: ignore[bad-assignment]
        return self.title

class Review(models.Model):
    book = models.ForeignKey(Book, on_delete=models.CASCADE, related_name="reviews")

class DefaultBook(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    title = models.CharField(max_length=10)

assert_type(Author.objects.annotate(t=models.F("defaultbook__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("books")).get().k, int | None)
assert_type(Author.objects.annotate(k=models.F("defaultbook")).get().k, int | None)
assert_type(Author.objects.annotate(k=models.F("defaultbook_set")).get().k, Any)
assert_type(Review.objects.annotate(k=models.F("book__author__books")).get().k, int | None)
assert_type(Book.objects.annotate(k=models.F("tags")).get().k, int | None)
assert_type(Book.objects.annotate(t=models.F("tags__label")).get().t, str | None)
assert_type(Tag.objects.annotate(k=models.F("tagged_book")).get().k, int | None)
assert_type(Tag.objects.annotate(t=models.F("tagged_book__title")).get().t, str | None)
assert_type(Tag.objects.annotate(k=models.F("tagged_books")).get().k, Any)
assert_type(Book.objects.annotate(t=models.F("draft_label")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("note")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("runtime_attr")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("runtime_field")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("label")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("helper")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("KIND")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("MAX_LEN")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("VERSION")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("objects")).get().t, Any)
assert_type(Book.objects.annotate(t=models.F("_state")).get().t, Any)
assert_type(Book.objects.annotate(k=models.F("author_id")).get().k, int)
assert_type(Permission.objects.annotate(k=models.F("content_type_id")).get().k, int)
assert_type(ContentType.objects.annotate(k=models.F("id")).get().k, int)
assert_type(User.objects.annotate(t=models.F("EMAIL_FIELD")).get().t, Any)
"#,
);

django_testcase!(
    test_annotate_reference_related_query_name_separate_from_accessor,
    r#"
from typing import Any, assert_type
from django.db import models
from django.db.models.fields.related_descriptors import RelatedManager

def dynamic_query_name() -> str:
    return "dynamic"

class Author(models.Model):
    name = models.CharField(max_length=10)

class Place(models.Model):
    name = models.CharField(max_length=10)

class Book(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="books",
        related_query_name="written_book",
    )
    title = models.CharField(max_length=10)

class HiddenBook(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="+",
        related_query_name="hidden_book",
    )
    title = models.CharField(max_length=10)

class SuppressedBook(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="+",
    )

class CustomSetBook(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="custom_set",
    )

class DynamicQueryBook(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="dynamic_books",
        related_query_name=dynamic_query_name(),
    )

class MetaDefaultBook(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_query_name="meta_query_book",
    )
    title = models.CharField(max_length=10)

    class Meta:
        default_related_name = "meta_books"

class Restaurant(models.Model):
    place = models.OneToOneField(
        Place,
        on_delete=models.CASCADE,
        related_name="dining_spot",
        related_query_name="eatery",
    )
    cuisine = models.CharField(max_length=10)

# Python reverse accessors still follow `related_name` / `default_related_name`.
assert_type(Author().books, RelatedManager[Book])
Author().written_book  # E: Object of class `Author` has no attribute `written_book`
Author().hidden_book  # E: Object of class `Author` has no attribute `hidden_book`
assert_type(Author().meta_books, RelatedManager[MetaDefaultBook])
assert_type(Place().dining_spot, Restaurant)
Place().eatery  # E: Object of class `Place` has no attribute `eatery`

# Query names follow `related_query_name` independently of Python accessors.
assert_type(Author.objects.annotate(k=models.F("written_book")).get().k, int | None)
assert_type(Author.objects.annotate(t=models.F("written_book__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("books")).get().k, Any)

assert_type(Author.objects.annotate(k=models.F("hidden_book")).get().k, int | None)
assert_type(Author.objects.annotate(t=models.F("hidden_book__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("suppressedbook")).get().k, Any)

assert_type(Author.objects.annotate(k=models.F("custom_set")).get().k, int | None)
assert_type(Author.objects.annotate(k=models.F("custom")).get().k, Any)

assert_type(Author.objects.annotate(k=models.F("dynamic_books")).get().k, Any)

assert_type(Author.objects.annotate(k=models.F("meta_query_book")).get().k, int | None)
assert_type(Author.objects.annotate(t=models.F("meta_query_book__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("meta_books")).get().k, Any)

assert_type(Place.objects.annotate(k=models.F("eatery")).get().k, int | None)
assert_type(Place.objects.annotate(t=models.F("eatery__cuisine")).get().t, str | None)
assert_type(Place.objects.annotate(k=models.F("dining_spot")).get().k, Any)
"#,
);

testcase!(
    test_annotate_reference_cross_module_related_query_name,
    {
        let mut env = django_env();
        env.add(
            "library",
            r#"
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=10)

class Book(models.Model):
    author = models.ForeignKey(
        Author,
        on_delete=models.CASCADE,
        related_name="books",
        related_query_name="written_book",
    )
    title = models.CharField(max_length=10)
"#,
        );
        env
    },
    r#"
from typing import Any, assert_type
from django.db import models
from library import Author

assert_type(Author.objects.annotate(k=models.F("written_book")).get().k, int | None)
assert_type(Author.objects.annotate(t=models.F("written_book__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("books")).get().k, Any)
"#,
);

testcase!(
    test_annotate_reference_explicitly_annotated_fields,
    django_env().enable_partially_unknown_type_error(),
    r#"
from typing import Any, assert_type
from django.db import models

class BitHandler:
    pass

class BitField(models.BigIntegerField):
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

class Author(models.Model):
    name = models.CharField(max_length=100)

class AbstractMessage(models.Model):
    class Meta:
        abstract = True

    flags: BitHandler = BitField()  # type: ignore[bad-assignment]

class Message(AbstractMessage):
    title: str = models.CharField(max_length=100)  # type: ignore[bad-assignment]
    author: Author = models.ForeignKey(Author, on_delete=models.CASCADE)  # type: ignore[bad-assignment]
    label: str = "draft"

    def reset(self) -> None:
        self.flags = BitHandler()

row = Message.objects.annotate(
    flags_copy=models.F("flags"),
    title_copy=models.F("title"),
    author_key=models.F("author"),
    author_id_copy=models.F("author_id"),
    author_name=models.F("author__name"),
).get()
assert_type(row.flags_copy, BitHandler)
assert_type(row.title_copy, str)
assert_type(row.author_key, int)
assert_type(row.author_id_copy, int)
assert_type(row.author_name, str)
Message.objects.annotate(flags=models.Value(1))  # E: Annotation `flags` conflicts with a field on model `Message`
Message.objects.annotate(author_id=models.Value(1))  # E: Annotation `author_id` conflicts with a field on model `Message`
Message.objects.annotate(label=models.Value("ok"))
"#,
);
